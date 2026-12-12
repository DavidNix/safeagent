//go:build !unix

package agent_test

import "testing"

// createFIFO creates a FIFO at path, skipping the test on platforms without
// mkfifo support.
func createFIFO(t *testing.T, path string) {
	t.Helper()
	t.Skip("fifo unsupported on this platform")
}
