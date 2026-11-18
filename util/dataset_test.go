package util

import (
	"fmt"
	"reflect"
	"testing"

	hdf5 "github.com/usace-cloud-compute/go-hdf5"
)

func TestLocalInt32Dataset(t *testing.T) {
	filepath := "/workspaces/go-hdf5/test-data/Duwamish_17110013.p01.hdf"
	datapath := "/Geometry/2D Flow Areas/Polygon Info"
	f, err := OpenFile(filepath)
	if err != nil {
		t.Fatal(err)
	}

	dataSet, err := NewHdfDataset(datapath, HdfReadOptions{
		Dtype:        reflect.Int32,
		File:         f,
		ReadOnCreate: true,
	})

	fmt.Println(dataSet)
	rowdata := make([]int32, 4)
	dataSet.ReadRow(0, &rowdata)
	fmt.Println(rowdata)
}

func TestS3Int32Dataset(t *testing.T) {
	filepath := "http://localhost:9000/project-data/testing/Duwamish_17110013.p01.hdf"
	datapath := "/Geometry/2D Flow Areas/Polygon Info"
	f, err := OpenFile(filepath)
	if err != nil {
		t.Fatal(err)
	}

	dataSet, err := NewHdfDataset(datapath, HdfReadOptions{
		Dtype:        reflect.Int32,
		File:         f,
		ReadOnCreate: true,
	})

	fmt.Println(dataSet)
	rowdata := make([]int32, 4)
	dataSet.ReadRow(0, &rowdata)
	fmt.Println(rowdata)
}

func TestS3Int32DatasetS3v2(t *testing.T) {
	filepath := "http://localhost:9000/project-data/testing/Duwamish_17110013.p01.hdf"
	datapath := "/Geometry/2D Flow Areas/Polygon Info"
	s3fapl := hdf5.H5FD_ROS3_FAPL{
		Authenticate:          true,
		AWS_REGION:            "us-east-1",
		AWS_ENDPOINT:          "http://localhost:9000",
		AWS_ACCESS_KEY_ID:     "myAccessKey",
		AWS_SECRET_ACCESS_KEY: "mySecretKey",
		AWS_SESSION_TOKEN:     "",
	}

	f, err := OpenS3File(filepath, s3fapl)
	if err != nil {
		t.Fatal(err)
	}

	dataSet, err := NewHdfDataset(datapath, HdfReadOptions{
		Dtype:        reflect.Int32,
		File:         f,
		ReadOnCreate: true,
	})

	fmt.Println(dataSet)
	rowdata := make([]int32, 4)
	dataSet.ReadRow(0, &rowdata)
	fmt.Println(rowdata)
}
