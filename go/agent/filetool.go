package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// decodeToolArgs validates raw JSON argument size and object shape, then
// decodes into dst while rejecting unknown fields.
func decodeToolArgs(toolName string, maxBytes int, arguments string, dst any) error {
	if maxBytes > 0 && len(arguments) > maxBytes {
		return fmt.Errorf("%s tool arguments exceed %d bytes", toolName, maxBytes)
	}
	var raw json.RawMessage
	if err := json.Unmarshal([]byte(arguments), &raw); err != nil {
		return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return fmt.Errorf("parse %s tool arguments: arguments must be a JSON object", toolName)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
	}
	return nil
}

// isBinary reports whether content contains binary control bytes: NUL, DEL, or
// a C0 control character other than the ordinary text controls tab, LF, and CR.
func isBinary(content []byte) bool {
	for _, b := range content {
		if b == 0 || b == 0x7f || (b < 0x20 && b != '\t' && b != '\n' && b != '\r') {
			return true
		}
	}
	return false
}

// sanitizeToolPath returns a host-path-safe form of p for error messages so a
// failure never leaks the caller's filesystem layout.
func sanitizeToolPath(p string) string {
	slash := filepath.ToSlash(p)
	if filepath.IsAbs(p) || strings.HasPrefix(p, "..") || slices.Contains(strings.Split(slash, "/"), "..") {
		return filepath.Base(p)
	}
	return p
}

// sanitizePathInRoot strips any host root prefix from errPath (falling back to
// target when errPath matches rootName) and applies sanitizeToolPath.
func sanitizePathInRoot(root *os.Root, target, errPath string) string {
	if root != nil {
		rootName := filepath.Clean(root.Name())
		if rootName != "" && rootName != "." {
			cleanErr := filepath.Clean(errPath)
			switch {
			case cleanErr == rootName:
				if target != "" {
					return sanitizeToolPath(target)
				}
				return "."
			case strings.HasPrefix(cleanErr, rootName+string(filepath.Separator)):
				rel := strings.TrimPrefix(cleanErr, rootName+string(filepath.Separator))
				return sanitizeToolPath(filepath.ToSlash(rel))
			}
		}
	}
	if errPath == "" && target != "" {
		return sanitizeToolPath(target)
	}
	return sanitizeToolPath(errPath)
}

// sanitizeToolErr redacts host filesystem paths carried by *os.PathError or
// *os.LinkError returned from *os.Root operations.
func sanitizeToolErr(root *os.Root, target string, err error) error {
	var pe *os.PathError
	if errors.As(err, &pe) {
		return &os.PathError{
			Op:   pe.Op,
			Path: formatToolPath(sanitizePathInRoot(root, target, pe.Path)),
			Err:  pe.Err,
		}
	}
	var le *os.LinkError
	if errors.As(err, &le) {
		return &os.LinkError{
			Op:  le.Op,
			Old: formatToolPath(sanitizePathInRoot(root, target, le.Old)),
			New: formatToolPath(sanitizePathInRoot(root, target, le.New)),
			Err: le.Err,
		}
	}
	return err
}
