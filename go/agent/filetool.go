package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"
)

// toolArgString parses a string argument while tracking presence via Set and
// rejecting explicit JSON null values.
type toolArgString struct {
	Value string
	Set   bool
}

func (s *toolArgString) UnmarshalJSON(b []byte) error {
	if bytes.Equal(bytes.TrimSpace(b), []byte("null")) {
		return errors.New("must be a string, not null")
	}
	var v string
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	s.Value = v
	s.Set = true
	return nil
}

// decodeToolArgs validates raw JSON argument size and object shape, then
// decodes into a pointer to a flat struct with explicit JSON field tags.
func decodeToolArgs(toolName string, maxBytes int, arguments string, dst any) error {
	if maxBytes > 0 && len(arguments) > maxBytes {
		return fmt.Errorf("%s tool arguments exceed %d bytes", toolName, maxBytes)
	}
	var raw json.RawMessage
	if err := json.Unmarshal([]byte(arguments), &raw); err != nil {
		return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
	}
	if !validToolUnicode(arguments) {
		return fmt.Errorf("parse %s tool arguments: invalid Unicode", toolName)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return fmt.Errorf("parse %s tool arguments: arguments must be a JSON object", toolName)
	}
	// Struct decoding folds case and silently overwrites duplicates. Resolve
	// each key by its exact tag and consume each field at most once.
	v := reflect.ValueOf(dst).Elem()
	fields := make(map[string]any, v.NumField())
	for i := range v.NumField() {
		name, _, _ := strings.Cut(v.Type().Field(i).Tag.Get("json"), ",")
		fields[name] = v.Field(i).Addr().Interface()
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if _, err := dec.Token(); err != nil {
		return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
	}
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
		}
		name := key.(string) // validated JSON object
		field, ok := fields[name]
		if !ok {
			return fmt.Errorf("parse %s tool arguments: json: unknown field %q", toolName, name)
		}
		if field == nil {
			return fmt.Errorf("parse %s tool arguments: duplicate field %q", toolName, name)
		}
		if err := dec.Decode(field); err != nil {
			return fmt.Errorf("parse %s tool arguments: %w", toolName, err)
		}
		fields[name] = nil
	}
	return nil
}

// encoding/json replaces invalid UTF-8 and unpaired surrogate escapes with
// U+FFFD. Reject them before a different path or different content is used.
// The input has already passed JSON syntax validation.
func validToolUnicode(s string) bool {
	if !utf8.ValidString(s) {
		return false
	}
	for {
		_, escape, ok := strings.Cut(s, "\\")
		if !ok {
			return true
		}
		if escape[0] != 'u' {
			s = escape[1:]
			continue
		}
		code, err := strconv.ParseUint(escape[1:5], 16, 16)
		if err != nil {
			return false
		}
		s = escape[5:]
		if !utf16.IsSurrogate(rune(code)) {
			continue
		}
		if len(s) < 6 || !strings.HasPrefix(s, "\\u") {
			return false
		}
		next, err := strconv.ParseUint(s[2:6], 16, 16)
		if err != nil || utf16.DecodeRune(rune(code), rune(next)) == utf8.RuneError {
			return false
		}
		s = s[6:]
	}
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
