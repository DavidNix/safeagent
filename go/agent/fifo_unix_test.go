//go:build unix

package agent_test

import (
	"syscall"
	"testing"
)

// createFIFO creates a FIFO at path, skipping the test on platforms without
// mkfifo support.
func createFIFO(t *testing.T, path string) {
	t.Helper()
	if err := syscall.Mkfifo(path, 0o600); err != nil {
		t.Fatalf("mkfifo %s: %v", path, err)
	}
}
