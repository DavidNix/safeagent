//go:build unix

package agent_test

import (
	"syscall"
	"testing"

	"github.com/stretchr/testify/require"
)

// createFIFO creates a FIFO at path, skipping the test on platforms without
// mkfifo support.
func createFIFO(t *testing.T, path string) {
	t.Helper()
	require.NoError(t, syscall.Mkfifo(path, 0o600))
}
