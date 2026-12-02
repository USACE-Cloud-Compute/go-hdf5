// Copyright ©2017 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package hdf5

import (
	"os"
	"reflect"
	"testing"
)

func osRemove(name string) {
	_ = os.Remove(name)
}

// scalarSpace returns a scalar dataspace.
func scalarSpace(t *testing.T) *Dataspace {
	t.Helper()
	space, err := CreateDataspace(S_SCALAR)
	if err != nil {
		t.Fatalf("CreateDataspace failed: %v", err)
	}
	return space
}

// simpleSpace returns a simple dataspace with the given dims (max dims = dims).
func simpleSpace(t *testing.T, dims ...uint) *Dataspace {
	t.Helper()
	space, err := CreateSimpleDataspace(dims, dims)
	if err != nil {
		t.Fatalf("CreateSimpleDataspace failed: %v", err)
	}
	return space
}

// makeAttr creates an attribute on dset with the given name, dtype and space,
// closes the space, and registers the attribute for cleanup.
func makeAttr(t *testing.T, dset *Dataset, name string, dtype *Datatype, space *Dataspace) *Attribute {
	t.Helper()
	defer space.Close()
	attr, err := dset.CreateAttribute(name, dtype, space)
	if err != nil {
		t.Fatalf("CreateAttribute(%q) failed: %v", name, err)
	}
	t.Cleanup(func() { attr.Close() })
	return attr
}

// newTestFileAndDset creates a fresh test file containing one empty dataset,
// registered for cleanup.
func newTestFileAndDset(t *testing.T) (*File, *Dataset) {
	t.Helper()
	f, err := CreateFile(fname, F_ACC_TRUNC)
	if err != nil {
		t.Fatalf("CreateFile failed: %v", err)
	}
	t.Cleanup(func() {
		f.Close()
		osRemove(fname)
	})
	dset, err := f.CreateDataset("dset", T_NATIVE_INT, scalarSpace(t))
	if err != nil {
		t.Fatalf("CreateDataset failed: %v", err)
	}
	t.Cleanup(func() { dset.Close() })
	return f, dset
}

// TestAttributeReadScalars exercises Read for every scalar type supported by
// NewDataTypeFromType.
func TestAttributeReadScalars(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	cases := []struct {
		name  string
		value interface{}
	}{
		{"bool", true},
		{"int", int(7)},
		{"int8", int8(-8)},
		{"int16", int16(-16)},
		{"int32", int32(-32)},
		{"int64", int64(-64)},
		{"uint", uint(9)},
		{"uint8", uint8(18)},
		{"uint16", uint16(216)},
		{"uint32", uint32(3216)},
		{"uint64", uint64(43216)},
		{"float32", float32(1.25)},
		{"float64", float64(2.5)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dtype, err := NewDatatypeFromValue(tc.value)
			if err != nil {
				t.Fatalf("NewDatatypeFromValue failed: %v", err)
			}
			defer dtype.Close()

			attr := makeAttr(t, dset, tc.name, dtype, scalarSpace(t))

			if err := attr.Write(tc.value, dtype); err != nil {
				t.Fatalf("Write failed: %v", err)
			}

			got := reflect.New(reflect.TypeOf(tc.value))
			if err := attr.Read(got.Interface(), dtype); err != nil {
				t.Fatalf("Read failed: %v", err)
			}
			if !reflect.DeepEqual(tc.value, got.Elem().Interface()) {
				t.Fatalf("round trip failed:\ngot = %v\nwant= %v\n", got.Elem().Interface(), tc.value)
			}
		})
	}
}

// TestAttributeReadArrayScalars exercises Read for fixed-length arrays of the
// scalar types supported by NewDataTypeFromType, using a scalar dataspace with
// an array datatype (as NewDataTypeFromType generates for Go arrays).
func TestAttributeReadArrayScalars(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	cases := []struct {
		name  string
		value interface{}
	}{
		{"[3]int8", [3]int8{1, 2, 3}},
		{"[4]int16", [4]int16{-1, -2, 3, 4}},
		{"[2]int32", [2]int32{100, -100}},
		{"[2]int64", [2]int64{1000, -1000}},
		{"[3]uint8", [3]uint8{0, 255, 128}},
		{"[2]uint16", [2]uint16{1, 65535}},
		{"[2]uint32", [2]uint32{1, 4294967295}},
		{"[2]uint64", [2]uint64{1, 18446744073709551615}},
		{"[2]float32", [2]float32{0.5, 1.5}},
		{"[2]float64", [2]float64{-0.5, 1.5}},
		{"[3]byte", [3]byte{128, 0, 255}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dtype, err := NewDatatypeFromValue(tc.value)
			if err != nil {
				t.Fatalf("NewDatatypeFromValue failed: %v", err)
			}
			defer dtype.Close()

			attr := makeAttr(t, dset, tc.name, dtype, scalarSpace(t))

			if err := attr.Write(tc.value, dtype); err != nil {
				t.Fatalf("Write failed: %v", err)
			}

			// Read into an array (original behaviour).
			gotArr := reflect.New(reflect.TypeOf(tc.value))
			if err := attr.Read(gotArr.Interface(), dtype); err != nil {
				t.Fatalf("Read (array) failed: %v", err)
			}
			if !reflect.DeepEqual(tc.value, gotArr.Elem().Interface()) {
				t.Fatalf("array round trip failed:\ngot = %v\nwant= %v\n", gotArr.Elem().Interface(), tc.value)
			}

			// Reading an array-typed attribute into a slice must fail:
			// the element count is the whole array, not its first dimension.
			// Reading an array-typed attribute into a flat slice must fail:
			// the attribute holds one (array) element, not a slice of them.
			sliceType := reflect.SliceOf(reflect.TypeOf(tc.value).Elem())
			gotSlicePtr := reflect.New(sliceType)
			gotSlicePtr.Elem().Set(reflect.MakeSlice(sliceType, reflect.TypeOf(tc.value).Len(), reflect.TypeOf(tc.value).Len()))
			if err := attr.Read(gotSlicePtr.Interface(), dtype); err == nil {
				t.Fatalf("expected error reading %v into %v", tc.value, sliceType)
			}
		})
	}
}

// TestAttributeReadSlices exercises Read of slice attributes created with
// simple (non-scalar) dataspaces and scalar element datatypes.
func TestAttributeReadSlices(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	cases := []struct {
		name  string
		dtype *Datatype
		dims  []uint
		value interface{}
	}{
		{"[]int8", T_NATIVE_INT8, []uint{4}, []int8{1, -2, 3, -4}},
		{"[]uint16", T_NATIVE_UINT16, []uint{3}, []uint16{0, 1, 65535}},
		{"[]float64", T_NATIVE_DOUBLE, []uint{3}, []float64{-1.5, 0, 2.25}},
		{"[]byte", T_NATIVE_CHAR, []uint{3}, []byte{'a', 'b', 'c'}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			attr := makeAttr(t, dset, tc.name, tc.dtype, simpleSpace(t, tc.dims...))

			if err := attr.Write(tc.value, tc.dtype); err != nil {
				t.Fatalf("Write failed: %v", err)
			}

			// Reading a multi-element attribute into a zero-length slice
			// must fail (extent mismatch).
			wrongLen := reflect.New(reflect.TypeOf(tc.value))
			wrongLen.Elem().Set(reflect.MakeSlice(reflect.TypeOf(tc.value), 0, 0))
			if err := attr.Read(wrongLen.Interface(), tc.dtype); err == nil {
				t.Fatalf("expected error reading into wrong-length slice")
			}

			// Read into a correctly-sized slice.
			sized := reflect.MakeSlice(reflect.TypeOf(tc.value), reflect.ValueOf(tc.value).Len(), reflect.ValueOf(tc.value).Len())
			sizedPtr := reflect.New(reflect.TypeOf(tc.value))
			sizedPtr.Elem().Set(sized)
			if err := attr.Read(sizedPtr.Interface(), tc.dtype); err != nil {
				t.Fatalf("Read (pre-sized slice) failed: %v", err)
			}
			if !reflect.DeepEqual(tc.value, sizedPtr.Elem().Interface()) {
				t.Fatalf("round trip failed:\ngot = %v\nwant= %v\n", sizedPtr.Elem().Interface(), tc.value)
			}

			// Reading a slice attribute into a fixed-size array of the
			// same length succeeds (the array is a valid flat buffer).
			if n := reflect.ValueOf(tc.value).Len(); n > 1 {
				arrType := reflect.ArrayOf(n, reflect.TypeOf(tc.value).Elem())
				gotArr := reflect.New(arrType)
				if err := attr.Read(gotArr.Interface(), tc.dtype); err != nil {
					t.Fatalf("Read (array) failed: %v", err)
				}
				wantArr := reflect.New(arrType).Elem()
				wantArr.Set(reflect.ValueOf(tc.value).Convert(arrType))
				if !reflect.DeepEqual(wantArr.Interface(), gotArr.Elem().Interface()) {
					t.Fatalf("array round trip failed:\ngot = %v\nwant= %v\n", gotArr.Elem().Interface(), wantArr.Interface())
				}

				// A shorter array must fail.
				shortArr := reflect.New(reflect.ArrayOf(n-1, reflect.TypeOf(tc.value).Elem()))
				if err := attr.Read(shortArr.Interface(), tc.dtype); err == nil {
					t.Fatalf("expected error reading %v into shorter array", tc.value)
				}
			}
		})
	}

	// Slice of 2-D element arrays: NewDatatypeFromType maps the element
	// type [2]int32 to a 1-D array type (size 8), so the whole slice is
	// one HDF5 element and the attribute is scalar. Only the first row
	// is stored; write and read the single element.
	t.Run("[][2]int32", func(t *testing.T) {
		elemType, err := NewDatatypeFromValue([2]int32{})
		if err != nil {
			t.Fatalf("NewDatatypeFromValue failed: %v", err)
		}
		defer elemType.Close()

		attr := makeAttr(t, dset, "[][2]int32", elemType, scalarSpace(t))

		want := [2]int32{1, 2}
		if err := attr.Write(want, elemType); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		got := [2]int32{}
		if err := attr.Read(&got, elemType); err != nil {
			t.Fatalf("Read failed: %v", err)
		}
		if got != want {
			t.Fatalf("round trip failed:\ngot = %v\nwant= %v\n", got, want)
		}

		// Writing a 2-row slice with this 1-element type only stores the
		// first element (HDF5 truncates to the attribute extent).
		vals := [][2]int32{{7, 8}, {9, 10}}
		if err := attr.Write(vals, elemType); err != nil {
			t.Fatalf("Write (slice) failed: %v", err)
		}
		got = [2]int32{}
		if err := attr.Read(&got, elemType); err != nil {
			t.Fatalf("Read (slice write) failed: %v", err)
		}
		if got != [2]int32{7, 8} {
			t.Fatalf("expected first row only, got %v", got)
		}
	})
}

// TestAttributeReadFixedString exercises Read of scalar and array
// fixed-length string attributes into the various Go string container types.
func TestAttributeReadFixedString(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	// --- scalar fixed string ---
	t.Run("scalar", func(t *testing.T) {
		dt := FixedGoStringDatatype(16)
		defer dt.Close()
		attr := makeAttr(t, dset, "fixedstr_scalar", dt, scalarSpace(t))

		want := "hello world"
		if err := attr.Write(want, dt); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		gotStr := ""
		if err := attr.Read(&gotStr, dt); err != nil {
			t.Fatalf("Read (string) failed: %v", err)
		}
		if gotStr != want {
			t.Fatalf("string round trip failed: got %q want %q", gotStr, want)
		}

		gotBytes := make([]byte, 16)
		if err := attr.Read(&gotBytes, dt); err != nil {
			t.Fatalf("Read ([]byte) failed: %v", err)
		}
		// The raw cell includes NUL padding.
		wantBytes := make([]byte, 16)
		copy(wantBytes, want)
		if !reflect.DeepEqual(wantBytes, gotBytes) {
			t.Fatalf("[]byte round trip failed: got %q want %q", string(gotBytes), string(wantBytes))
		}

		gotCell := make([]string, 1)
		if err := attr.Read(&gotCell, dt); err != nil {
			t.Fatalf("Read ([]string) failed: %v", err)
		}
		if gotCell[0] != want {
			t.Fatalf("[]string round trip failed: got %q want %q", gotCell[0], want)
		}
	})

	// --- 1-D array of fixed strings ---
	t.Run("array_1d", func(t *testing.T) {
		dt := FixedGoStringDatatype(8)
		defer dt.Close()
		vals := []string{"alpha", "be ta", "g", ""}
		attr := makeAttr(t, dset, "fixedstr_1d", dt, simpleSpace(t, uint(len(vals))))

		if err := attr.Write(vals, dt); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		gotSlice := make([]string, len(vals))
		if err := attr.Read(&gotSlice, dt); err != nil {
			t.Fatalf("Read ([]string) failed: %v", err)
		}
		if !reflect.DeepEqual(vals, gotSlice) {
			t.Fatalf("[]string round trip failed:\ngot = %v\nwant= %v\n", gotSlice, vals)
		}

		type cell [8]byte
		gotCells := make([]cell, len(vals))
		if err := attr.Read(&gotCells, dt); err != nil {
			t.Fatalf("Read ([][8]byte) failed: %v", err)
		}
		for i, c := range vals {
			wantCell := cell{}
			copy(wantCell[:], c)
			if gotCells[i] != wantCell {
				t.Fatalf("cell %d mismatch: got %v want %v", i, gotCells[i], wantCell)
			}
		}

		// Wrong-length container must fail.
		bad := make([]string, len(vals)+1)
		if err := attr.Read(&bad, dt); err == nil {
			t.Fatalf("expected error reading into wrong-length []string")
		}
	})

	// --- 2-D array of fixed strings (the old ReadFixedStringArray use case) ---
	t.Run("array_2d", func(t *testing.T) {
		dt := FixedGoStringDatatype(8)
		defer dt.Close()
		rows, cols := 2, 3
		var vals []string
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				vals = append(vals, string(rune('a'+r))+" "+string(rune('0'+c)))
			}
		}
		attr := makeAttr(t, dset, "fixedstr_2d", dt, simpleSpace(t, uint(rows), uint(cols)))

		if err := attr.Write(vals, dt); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		got := make([]string, rows*cols)
		if err := attr.Read(&got, dt); err != nil {
			t.Fatalf("Read ([]string) failed: %v", err)
		}
		if !reflect.DeepEqual(vals, got) {
			t.Fatalf("round trip failed:\ngot = %v\nwant= %v\n", got, vals)
		}
	})
}

// TestAttributeReadVariableString exercises Read of variable-length string
// attributes (scalar and array).
func TestAttributeReadVariableString(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	t.Run("scalar", func(t *testing.T) {
		dt, err := T_GO_STRING.Copy()
		if err != nil {
			t.Fatalf("T_GO_STRING.Copy() failed: %v", err)
		}
		defer dt.Close()
		attr := makeAttr(t, dset, "vlenstr_scalar", dt, scalarSpace(t))

		want := "variable length"
		if err := attr.Write(want, dt); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		got := ""
		if err := attr.Read(&got, dt); err != nil {
			t.Fatalf("Read failed: %v", err)
		}
		if got != want {
			t.Fatalf("round trip failed: got %q want %q", got, want)
		}
	})

	t.Run("array", func(t *testing.T) {
		dt, err := T_GO_STRING.Copy()
		if err != nil {
			t.Fatalf("T_GO_STRING.Copy() failed: %v", err)
		}
		defer dt.Close()
		vals := []string{"one", "two longer", "three", ""}
		attr := makeAttr(t, dset, "vlenstr_array", dt, simpleSpace(t, uint(len(vals))))

		if err := attr.Write(vals, dt); err != nil {
			t.Fatalf("Write failed: %v", err)
		}

		got := make([]string, len(vals))
		if err := attr.Read(&got, dt); err != nil {
			t.Fatalf("Read failed: %v", err)
		}
		if !reflect.DeepEqual(vals, got) {
			t.Fatalf("round trip failed:\ngot = %v\nwant= %v\n", got, vals)
		}
	})
}

// TestAttributeReadStruct exercises Read of a compound (struct) attribute.
func TestAttributeReadStruct(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	type point struct {
		X int32
		Y float64
	}

	_, dset := newTestFileAndDset(t)

	dtype, err := NewDatatypeFromValue(point{})
	if err != nil {
		t.Fatalf("NewDatatypeFromValue failed: %v", err)
	}
	defer dtype.Close()

	attr := makeAttr(t, dset, "struct", dtype, scalarSpace(t))

	want := point{X: -5, Y: 3.5}
	if err := attr.Write(want, dtype); err != nil {
		t.Fatalf("Write failed: %v", err)
	}

	got := point{}
	if err := attr.Read(&got, dtype); err != nil {
		t.Fatalf("Read failed: %v", err)
	}
	if got != want {
		t.Fatalf("round trip failed: got %+v want %+v", got, want)
	}
}

// TestAttributeReadErrors covers basic argument validation in Read.
func TestAttributeReadErrors(t *testing.T) {
	DisplayErrors(true)
	defer DisplayErrors(false)

	_, dset := newTestFileAndDset(t)

	dtype, err := T_NATIVE_INT32.Copy()
	if err != nil {
		t.Fatalf("T_NATIVE_INT32.Copy() failed: %v", err)
	}
	defer dtype.Close()

	attr := makeAttr(t, dset, "err_attr", dtype, scalarSpace(t))
	if err := attr.Write(int32(1), dtype); err != nil {
		t.Fatalf("Write failed: %v", err)
	}

	t.Run("non-pointer", func(t *testing.T) {
		if err := attr.Read(int32(0), dtype); err == nil {
			t.Fatalf("expected error reading into non-pointer")
		}
	})

	t.Run("mismatched-dtype", func(t *testing.T) {
		bad, err := T_NATIVE_FLOAT.Copy()
		if err != nil {
			t.Fatalf("T_NATIVE_FLOAT.Copy() failed: %v", err)
		}
		defer bad.Close()
		var v int32
		if err := attr.Read(&v, bad); err == nil {
			t.Fatalf("expected error reading with mismatched dtype")
		}
	})

	t.Run("wrong-length-slice", func(t *testing.T) {
		bad := make([]int32, 5)
		if err := attr.Read(&bad, dtype); err == nil {
			t.Fatalf("expected error reading scalar attribute into 5-element slice")
		}
	})
}
