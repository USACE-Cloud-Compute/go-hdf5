// Copyright ©2017 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package hdf5

// #include "hdf5.h"
// #include <stdlib.h>
// #include <string.h>
import "C"

import (
	"fmt"
	"reflect"
	"strings"
	"sync"
	"unsafe"
)

type Attribute struct {
	Identifier
}

func newAttribute(id C.hid_t) *Attribute {
	return &Attribute{Identifier{id}}
}

func createAttribute(id C.hid_t, name string, dtype *Datatype, dspace *Dataspace, acpl *PropList) (*Attribute, error) {
	c_name := C.CString(name)
	defer C.free(unsafe.Pointer(c_name))
	hid := C.H5Acreate2(id, c_name, dtype.id, dspace.id, acpl.id, P_DEFAULT.id)
	if err := checkID(hid); err != nil {
		return nil, err
	}
	return newAttribute(hid), nil
}

func openAttribute(id C.hid_t, name string) (*Attribute, error) {
	c_name := C.CString(name)
	defer C.free(unsafe.Pointer(c_name))

	hid := C.H5Aopen(id, c_name, P_DEFAULT.id)
	if err := checkID(hid); err != nil {
		return nil, err
	}
	return newAttribute(hid), nil
}

// extentSizeOnce computes the number of elements in the attribute's
// dataspace (1 for scalar dataspaces) and caches it for the lifetime
// of the Attribute. The dataspace returned by Space() is a copy that
// must be closed, so it cannot be reused across calls.
var extentSizeMu sync.Mutex

var extentSizeCache = map[C.hid_t]struct {
	n  int
	ok bool
}{}

func (s *Attribute) extentSize() (int, error) {
	extentSizeMu.Lock()
	defer extentSizeMu.Unlock()
	if c, found := extentSizeCache[s.id]; found {
		if !c.ok {
			return 0, fmt.Errorf("hdf5: could not determine attribute dataspace extent")
		}
		return c.n, nil
	}
	n := 1
	if sp := s.Space(); sp != nil {
		spClosed := false
		defer func() {
			if !spClosed {
				sp.Close()
			}
		}()
		if sp.IsSimple() {
			rank := sp.SimpleExtentNDims()
			if rank > 0 {
				dims, _, err := sp.SimpleExtentDims()
				if err != nil {
					extentSizeCache[s.id] = struct {
						n  int
						ok bool
					}{0, false}
					return 0, fmt.Errorf("hdf5: could not determine attribute dataspace dims: %v", err)
				}
				for _, d := range dims {
					n *= int(d)
				}
			}
		}
	}
	extentSizeCache[s.id] = struct {
		n  int
		ok bool
	}{n, true}
	return n, nil
}

// forgetExtentSize removes the cached extent for s (call after Close).
func (s *Attribute) forgetExtentSize() {
	extentSizeMu.Lock()
	delete(extentSizeCache, s.id)
	extentSizeMu.Unlock()
}

func attributeExists(id C.hid_t, attrname string) bool {
	c_name := C.CString(attrname)
	defer C.free(unsafe.Pointer(c_name))
	e := C.H5Aexists(id, c_name)
	return e > 0
}

// Access the type of an attribute
func (s *Attribute) GetType() Identifier {
	ftype := C.H5Aget_type(s.id)
	return Identifier{ftype}
}

// Close releases and terminates access to an attribute.
func (s *Attribute) Close() error {
	s.forgetExtentSize()
	return s.closeWith(h5aclose)
}

func h5aclose(id C.hid_t) C.herr_t {
	return C.H5Aclose(id)
}

// Space returns an identifier for a copy of the dataspace for a attribute.
func (s *Attribute) Space() *Dataspace {
	hid := C.H5Aget_space(s.id)
	if int(hid) > 0 {
		return newDataspace(hid)
	}
	return nil
}

// Read reads raw data from an attribute into a buffer.
//
// data must be a pointer. Supported element types are:
//
//   - scalars (int, int8..64, uint, uint8..64, float32/64, bool),
//   - strings (both variable- and fixed-length HDF5 string types),
//   - arrays and slices of any of the above (e.g. []int32, [3]float64,
//     []byte, []string for fixed-length string attributes),
//   - structs with HDF5-representable fields,
//   - pointers to any of the above.
//
// The HDF5 datatype of the attribute is always used. The dtype argument
// is deprecated and, when non-nil, must be compatible with the
// attribute's datatype.
//
// For slices, data must already have the correct length (matching the
// attribute's dataspace extent); it is resized in place, not reallocated.
func (s *Attribute) Read(data interface{}, dtype *Datatype) error {
	rv := reflect.ValueOf(data)
	if rv.Kind() != reflect.Ptr || !rv.CanInterface() {
		return fmt.Errorf("hdf5: read expects a pointer value")
	}
	v := reflect.Indirect(rv)

	dtAttr, err := copyDatatype(s.GetType().id)
	if err != nil {
		return fmt.Errorf("hdf5: could not access attribute datatype: %v", err)
	}
	defer dtAttr.Close()

	if dtype != nil {
		if !dtAttr.Equal(dtype) {
			return fmt.Errorf("hdf5: provided datatype does not match attribute datatype")
		}
	}

	isVlenStr := C.H5Tis_variable_str(dtAttr.id) != 0
	if isVlenStr {
		return s.readVariableStrings(v, dtAttr)
	}
	if v.Kind() == reflect.String && dtAttr.Class() == T_STRING {
		return s.readFixedString(v, dtAttr)
	}

	// Determine the number of elements in the attribute.
	n, err := s.extentSize()
	if err != nil {
		return err
	}

	// Fixed-length string element type: read into a raw byte buffer and
	// split into the requested string container.
	if dtAttr.Class() == T_STRING && isStringContainer(v) {
		return s.readFixedStringContainer(v, dtAttr, n)
	}

	// Plain (non-string) element types: copy directly into the caller's
	// buffer (scalar, array, slice or struct).
	var buf unsafe.Pointer
	switch v.Kind() {
	case reflect.Array:
		if v.Len() < n {
			return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
		}
		buf = unsafe.Pointer(v.UnsafeAddr())
	case reflect.Slice:
		if v.Len() != n {
			return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
		}
		if v.Len() == 0 {
			if v.CanSet() {
				v.Set(reflect.MakeSlice(v.Type(), n, n))
			} else {
				return fmt.Errorf("hdf5: cannot read into empty slice")
			}
		}
		buf = unsafe.Pointer(v.UnsafePointer())
	default:
		// Scalars and structs are read directly in place.
		buf = unsafe.Pointer(v.UnsafeAddr())
	}
	if buf == nil {
		return fmt.Errorf("hdf5: cannot read into %s", v.Kind())
	}
	return s.readRaw(dtAttr, n, buf)
}

// readRaw performs the low-level H5Aread into buf, which must point to
// memory covering the attribute's full extent (element size times the
// number of elements).
func (s *Attribute) readRaw(dtAttr *Datatype, n int, buf unsafe.Pointer) error {
	// H5Aread rejects Go pointers that contain Go pointers, so always
	// stage the data through C memory.
	elemSize := dtAttr.Size()
	total := C.ulong(elemSize * uint(n))
	cbuf := C.malloc(total)
	defer C.free(cbuf)
	C.memset(cbuf, 0, total)
	if err := h5err(C.H5Aread(s.id, dtAttr.id, cbuf)); err != nil {
		return err
	}
	C.memcpy(buf, cbuf, total)
	return nil
}

// readFixedString reads a single (scalar) fixed-length string attribute
// into a Go string.
func (s *Attribute) readFixedString(v reflect.Value, dtAttr *Datatype) error {
	dlen := int(dtAttr.Size())
	memsize := C.ulong((dlen + 1) * int(unsafe.Sizeof(byte(0))))
	//////////// malloc+memset as before: hdf5 allocations in memory that was free'ed but not cleared
	cptr := unsafe.Pointer(C.malloc(memsize))
	defer C.free(cptr)
	C.memset(cptr, 0, memsize)
	cstr := (*C.char)(cptr)
	if err := h5err(C.H5Aread(s.id, dtAttr.id, cptr)); err != nil {
		return err
	}
	v.SetString(C.GoString(cstr))
	return nil
}

// isStringContainer reports whether v is a Go string container
// (string, []byte, [N]byte, []string or [N]string) suitable for
// receiving fixed-length string attribute data.
func isStringContainer(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.String:
		return true
	case reflect.Slice, reflect.Array:
		switch v.Type().Elem().Kind() {
		case reflect.Uint8, reflect.String:
			return true
		}
	}
	return false
}

// readFixedStringContainer reads a fixed-length string attribute with a
// possibly non-scalar dataspace into a Go string container ([]byte,
// [N]byte, []string or [N]string).
func (s *Attribute) readFixedStringContainer(v reflect.Value, dtAttr *Datatype, n int) error {
	dlen := int(dtAttr.Size())
	total := dlen * n
	if total == 0 {
		return fmt.Errorf("hdf5: invalid attribute extent for fixed string read: %d elements", n)
	}

	// Read into a zeroed buffer padded with one extra byte so that
	// C.GoStringN can always find a terminator.
	bufBytes := make([]byte, total)
	raw := make([]byte, total+1)
	rc := C.H5Aread(s.id, dtAttr.id, unsafe.Pointer((*reflect.SliceHeader)(unsafe.Pointer(&raw)).Data))
	if err := h5err(rc); err != nil {
		return err
	}
	copy(bufBytes, raw[:total])

	switch v.Kind() {
	case reflect.String:
		if n != 1 {
			return fmt.Errorf("hdf5: cannot read %d-element string attribute into a string", n)
		}
		v.SetString(C.GoStringN((*C.char)(unsafe.Pointer(&bufBytes[0])), C.int(dlen)))
		return nil
	case reflect.Slice:
		switch v.Type().Elem().Kind() {
		case reflect.Uint8:
			elemType := v.Type().Elem()
			if elemType.Kind() == reflect.Uint8 && v.Len() == dlen {
				// Single cell into a flat []byte: keep the full cell.
				if n != 1 {
					return fmt.Errorf("hdf5: cannot read %d-element string attribute into []byte", n)
				}
				copy(v.Slice(0, dlen).Bytes(), bufBytes[:dlen])
				return nil
			}
			if v.Len() != n {
				return fmt.Errorf("hdf5: read buffer has %d cells, attribute has %d", v.Len(), n)
			}
			switch elemType.Kind() {
			case reflect.Array:
				if elemType.Elem().Kind() != reflect.Uint8 || elemType.Len() != dlen {
					return fmt.Errorf("hdf5: read buffer cells have wrong size, want [N]byte of %d", dlen)
				}
				for i := 0; i < n; i++ {
					copy(v.Index(i).Bytes(), bufBytes[i*dlen:(i+1)*dlen])
				}
				return nil
			default:
				return fmt.Errorf("hdf5: cannot read fixed string attribute into %s", v.Type())
			}
		case reflect.String:
			if v.Len() != n {
				if v.IsNil() && v.CanSet() {
					v.SetLen(n)
				} else {
					return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
				}
			}
			for i := 0; i < n; i++ {
				v.Index(i).SetString(cellToString(bufBytes[i*dlen:(i+1)*dlen], dlen))
			}
			return nil
		}
	case reflect.Array:
		switch v.Type().Elem().Kind() {
		case reflect.Uint8:
			if v.Len() != dlen {
				return fmt.Errorf("hdf5: read array has %d elements, attribute cell has %d", v.Len(), dlen)
			}
			copy(v.Slice(0, dlen).Bytes(), bufBytes[:dlen])
			return nil
		case reflect.String:
			if v.Len() != n {
				return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
			}
			for i := 0; i < n; i++ {
				v.Index(i).SetString(cellToString(bufBytes[i*dlen:(i+1)*dlen], dlen))
			}
			return nil
		}
	}
	return fmt.Errorf("hdf5: cannot read fixed string attribute into %s", v.Type())
}

// cellToString converts one fixed-length string cell to a Go string,
// stripping trailing NUL padding only (spaces are preserved).
func cellToString(cell []byte, dlen int) string {
	k := dlen
	for k > 0 && cell[k-1] == 0 {
		k--
	}
	return string(cell[:k])
}

// readVariableStrings reads a variable-length string attribute into a
// Go string (scalar attribute) or []string / [N]string (multi-element
// attribute).
func (s *Attribute) readVariableStrings(v reflect.Value, dtAttr *Datatype) error {
	// The vlen datatype stores an H5T_vlen_t pointer in the buffer.
	type vlenPtr struct{ p *byte }

	n, err := s.extentSize()
	if err != nil {
		return err
	}

	buf := make([]vlenPtr, n)
	rc := C.H5Aread(s.id, dtAttr.id, unsafe.Pointer((*reflect.SliceHeader)(unsafe.Pointer(&buf)).Data))
	if err := h5err(rc); err != nil {
		return err
	}

	strs := make([]string, n)
	for i := range buf {
		if buf[i].p != nil {
			strs[i] = C.GoString((*C.char)(unsafe.Pointer(buf[i].p)))
		}
	}
	// Release the HDF5-managed string memory.
	C.H5Dvlen_reclaim(dtAttr.id, s.Space().id, C.H5P_DEFAULT, unsafe.Pointer((*reflect.SliceHeader)(unsafe.Pointer(&buf)).Data))

	switch v.Kind() {
	case reflect.String:
		if n != 1 {
			return fmt.Errorf("hdf5: cannot read %d-element string attribute into a string", n)
		}
		v.SetString(strs[0])
		return nil
	case reflect.Slice:
		if v.Type().Elem().Kind() != reflect.String {
			return fmt.Errorf("hdf5: cannot read variable string attribute into %s", v.Type())
		}
		if v.Len() != n {
			if v.IsNil() && v.CanSet() {
				v.SetLen(n)
			} else {
				return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
			}
		}
		for i := range strs {
			v.Index(i).SetString(strs[i])
		}
		return nil
	case reflect.Array:
		if v.Type().Elem().Kind() != reflect.String {
			return fmt.Errorf("hdf5: cannot read variable string attribute into %s", v.Type())
		}
		if v.Len() != n {
			return fmt.Errorf("hdf5: read buffer has %d elements, attribute has %d", v.Len(), n)
		}
		for i := range strs {
			v.Index(i).SetString(strs[i])
		}
		return nil
	}
	return fmt.Errorf("hdf5: cannot read variable string attribute into %s", v.Type())
}

// ReadFixedStringArray reads a 2-D fixed-length string attribute into a
// [][]string matrix.
//
// Deprecated: ReadFixedStringArray is broken (it reads into a single
// scalar string buffer and panics on non-2-D attributes) and will be
// removed in the near future. Use Read with a pre-allocated
// [][]byte/[][]string-compatible buffer, e.g. []string or [][N]byte,
// instead.
func (s *Attribute) ReadFixedStringArray() ([][]string, error) {
	at := s.GetType()
	dt := NewDatatype(at.HID())
	defer dt.Close()
	strSize := dt.Size()

	attrSpace := s.Space()
	defer attrSpace.Close()

	dims, maxdims, err := attrSpace.SimpleExtentDims()
	fmt.Println(maxdims)
	if err != nil {
		return nil, err
	}
	rows, cols := int(dims[0]), int(dims[1])

	readStr := ""
	if err := s.ReadDepricated(&readStr, dt); err != nil {
		return nil, err
	}
	return parseStringBufferToMatrix(readStr, int(strSize), rows, cols), nil
}

// ReadDepricated is the original Read implementation.
//
// Deprecated: ReadDepricated is retained only for reference. Use Read,
// which handles arrays, slices and string arrays correctly.
func (s *Attribute) ReadDepricated(data interface{}, dtype *Datatype) error {
	var (
		addr unsafe.Pointer
		rv   = reflect.ValueOf(data)
	)
	if rv.Kind() != reflect.Ptr {
		return fmt.Errorf("hdf5: read expects a pointer value")
	}
	v := reflect.Indirect(rv)

	switch v.Kind() {

	case reflect.Array:
		addr = unsafe.Pointer(v.UnsafeAddr())

	case reflect.String:
		dtAttr, err := copyDatatype(s.GetType().id)
		if err != nil {
			return fmt.Errorf("hdf5: could not access attribute datatype: %v", err)
		}
		defer dtAttr.Close()

		dtype = dtAttr
		dlen := dtype.Size()
		//////////// replaced original line commented out below to add a memset
		////////////   due to hdf5 allocations in memory that was free'ed but not cleared
		memsize := C.ulong(uint(unsafe.Sizeof(byte(0))) * (dlen + 1))
		cptr := unsafe.Pointer(C.malloc(memsize))
		C.memset(cptr, 0, memsize)
		cstr := (*C.char)(cptr)
		////////////
		//cstr := (*C.char)(unsafe.Pointer(C.malloc(C.ulong(uint(unsafe.Sizeof(byte(0))) * (dlen + 1)))))		defer C.free(unsafe.Pointer(cstr))
		switch {
		case C.H5Tis_variable_str(dtAttr.Identifier.id) != 0:
			addr = unsafe.Pointer(&cstr)
		default:
			addr = unsafe.Pointer(cstr)
		}
		defer func() {
			v.SetString(C.GoString(cstr))
		}()

	default:
		addr = unsafe.Pointer(v.UnsafeAddr())
	}

	rc := C.H5Aread(s.id, dtype.id, addr)
	err := h5err(rc)
	return err
}

// Write writes raw data from a buffer to an attribute.
func (s *Attribute) Write(data interface{}, dtype *Datatype) error {
	var addr unsafe.Pointer
	rv := reflect.ValueOf(data)
	v := rv
	if rv.Kind() == reflect.Ptr {
		v = reflect.Indirect(rv)
	}

	// Determine the HDF5 datatype to use for the write.
	var dtid C.hid_t
	if dtype != nil {
		dtid = dtype.id
	} else {
		dtid = C.H5Aget_type(s.id)
	}

	switch v.Kind() {

	case reflect.Array:
		// H5Awrite rejects Go pointers that contain Go pointers, so
		// stage the data through C memory.
		total := v.Type().Size()
		cbuf := C.malloc(C.size_t(total))
		defer C.free(cbuf)
		if v.CanAddr() {
			C.memcpy(cbuf, unsafe.Pointer(v.UnsafeAddr()), C.size_t(total))
		} else {
			tmp := reflect.New(v.Type())
			tmp.Elem().Set(v)
			C.memcpy(cbuf, unsafe.Pointer(tmp.Pointer()), C.size_t(total))
		}
		addr = cbuf

	case reflect.Slice:
		if v.Len() == 0 {
			addr = nil
			break
		}
		if v.Type().Elem().Kind() == reflect.String {
			// Strings: H5Awrite expects a C buffer of H5T_vlen_t
			// pointers (variable-length types) or padded char cells
			// (fixed-length types).
			cstrs := make([]*C.char, v.Len())
			for i := 0; i < v.Len(); i++ {
				cstrs[i] = C.CString(v.Index(i).String())
			}
			isVlen := C.H5Tis_variable_str(dtid) != 0
			if isVlen {
				cbuf := C.malloc(C.size_t(v.Len()) * C.size_t(unsafe.Sizeof(uintptr(0))))
				defer C.free(cbuf)
				cbufPtrs := (*[1 << 28]uintptr)(cbuf)
				for i := 0; i < v.Len(); i++ {
					cbufPtrs[i] = uintptr(unsafe.Pointer(cstrs[i]))
				}
				addr = cbuf
			} else {
				cellSize := 0
				if dtype != nil {
					cellSize = int(dtype.Size())
				}
				if cellSize == 0 {
					for i := 0; i < v.Len(); i++ {
						if l := len(v.Index(i).String()); l > cellSize {
							cellSize = l
						}
					}
					cellSize++
				}
				cbuf := C.malloc(C.size_t(v.Len()) * C.size_t(cellSize))
				defer C.free(cbuf)
				C.memset(cbuf, 0, C.size_t(v.Len())*C.size_t(cellSize))
				p := (*[1 << 30]byte)(cbuf)
				for i := 0; i < v.Len(); i++ {
					n := C.size_t(len(v.Index(i).String()))
					if int(n) > cellSize {
						n = C.size_t(cellSize)
					}
					C.memcpy(unsafe.Pointer(&p[i*cellSize]), unsafe.Pointer(cstrs[i]), n)
				}
				addr = cbuf
			}
			defer func() {
				for _, c := range cstrs {
					C.free(unsafe.Pointer(c))
				}
			}()
		} else {
			// All other slices: stage the backing array through C
			// memory (H5Awrite rejects Go pointers that contain Go
			// pointers).
			elemSize := v.Type().Elem().Size()
			total := C.size_t(v.Len()) * C.size_t(elemSize)
			cbuf := C.malloc(total)
			defer C.free(cbuf)
			C.memcpy(cbuf, v.UnsafePointer(), total)
			addr = cbuf
		}

	case reflect.String:
		str := C.CString(v.String())
		defer C.free(unsafe.Pointer(str))
		if C.H5Tis_variable_str(dtid) != 0 {
			// Variable-length string: H5Awrite expects a buffer of
			// H5T_vlen_t pointers.
			type vlenPtr struct{ p *byte }
			buf := [1]vlenPtr{vlenPtr{p: (*byte)(unsafe.Pointer(str))}}
			addr = unsafe.Pointer(&buf[0])
		} else {
			// Fixed-length string: stage through C memory.
			cellSize := 0
			if dtype != nil {
				cellSize = int(dtype.Size())
			}
			if cellSize == 0 {
				cellSize = len(v.String()) + 1
			}
			cbuf := C.malloc(C.size_t(cellSize))
			defer C.free(cbuf)
			C.memset(cbuf, 0, C.size_t(cellSize))
			n := C.size_t(len(v.String()))
			if n > C.size_t(cellSize) {
				n = C.size_t(cellSize)
			}
			C.memcpy(cbuf, unsafe.Pointer(str), n)
			addr = cbuf
		}

	case reflect.Ptr:
		addr = unsafe.Pointer(v.Pointer())

	default:
		// Scalars and structs: stage through C memory.
		total := v.Type().Size()
		cbuf := C.malloc(C.size_t(total))
		defer C.free(cbuf)
		if v.CanAddr() {
			C.memcpy(cbuf, unsafe.Pointer(v.UnsafeAddr()), C.size_t(total))
		} else {
			tmp := reflect.New(v.Type())
			tmp.Elem().Set(v)
			C.memcpy(cbuf, unsafe.Pointer(tmp.Pointer()), C.size_t(total))
		}
		addr = cbuf
	}

	rc := C.H5Awrite(s.id, dtid, addr)
	err := h5err(rc)
	return err
}

func parseStringBufferToMatrix(buffer string, stringlen int, rows int, cols int) [][]string {
	matrix := make([][]string, rows)
	for i := 0; i < rows; i++ {
		matrixrow := make([]string, cols)
		for j := 0; j < cols; j++ {
			position := (i*cols + j) * stringlen
			matrixrow[j] = strings.TrimSpace(buffer[position : position+stringlen])
		}
		matrix[i] = matrixrow
	}
	return matrix
}
