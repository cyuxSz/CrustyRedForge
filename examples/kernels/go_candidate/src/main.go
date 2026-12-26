// Same answers as examples/kernels/rust_baseline/src/main.rs: for each frame, the number of
// `key=value` records, the sum of the numeric values and an FNV-1a hash of the keys.
package main

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
)

const (
	fnvOffset = 0xCBF29CE484222325
	fnvPrime  = 0x00000100000001B3
)

// parseNumber reads an unsigned decimal. It reports false when it is empty, has other bytes or
// does not fit.
func parseNumber(digits []byte) (uint64, bool) {
	if len(digits) == 0 {
		return 0, false
	}
	var total uint64
	for _, c := range digits {
		d := uint64(c - '0')
		if d > 9 || total > (math.MaxUint64-d)/10 {
			return 0, false
		}
		total = total*10 + d
	}
	return total, true
}

func summarize(frame []byte) (count, sum, hash uint64) {
	hash = fnvOffset
	key := 0
	equals := -1
	finish := func(end int) {
		if equals > key {
			count++
			for _, c := range frame[key:equals] {
				hash = (hash ^ uint64(c)) * fnvPrime
			}
			if value, ok := parseNumber(frame[equals+1 : end]); ok {
				sum += value
			}
		}
		key = end + 1
		equals = -1
	}
	for key < len(frame) {
		end := len(frame)
		if n := bytes.IndexByte(frame[key:], ';'); n >= 0 {
			end = key + n
		}
		if n := bytes.IndexByte(frame[key:end], '\n'); n >= 0 {
			end = key + n
		}
		if n := bytes.IndexByte(frame[key:end], '='); n >= 0 {
			equals = key + n
		}
		finish(end)
	}
	return count, sum, hash
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<16)
	out := bufio.NewWriterSize(os.Stdout, 1<<16)
	var frame []byte
	var length [4]byte
	var answer [28]byte
	binary.LittleEndian.PutUint32(answer[:], 24)
	for {
		if _, err := io.ReadFull(in, length[:]); err == io.EOF {
			break
		} else if err != nil {
			os.Exit(1)
		}
		size := int(binary.LittleEndian.Uint32(length[:]))
		if size > cap(frame) {
			frame = make([]byte, size)
		}
		frame = frame[:size]
		if _, err := io.ReadFull(in, frame); err != nil {
			os.Exit(1)
		}
		count, sum, hash := summarize(frame)
		binary.LittleEndian.PutUint64(answer[4:], count)
		binary.LittleEndian.PutUint64(answer[12:], sum)
		binary.LittleEndian.PutUint64(answer[20:], hash)
		if _, err := out.Write(answer[:]); err != nil {
			os.Exit(1)
		}
	}
	if err := out.Flush(); err != nil {
		os.Exit(1)
	}
}
