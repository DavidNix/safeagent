//go:build !unix

package agent

import "os"

// openReadOnlyNonBlocking opens name under root read-only. Non-unix platforms
// do not expose O_NONBLOCK in syscall; a plain open does not block on a FIFO.
func openReadOnlyNonBlocking(root *os.Root, name string) (*os.File, error) {
	return root.Open(name)
}
