//go:build unix

package agent

import (
	"os"
	"syscall"
)

// openReadOnlyNonBlocking opens name under root read-only without blocking on a
// FIFO or other blocking target, so a content read can never hang waiting for a
// writer.
func openReadOnlyNonBlocking(root *os.Root, name string) (*os.File, error) {
	return root.OpenFile(name, os.O_RDONLY|syscall.O_NONBLOCK, 0)
}
