package agent

import (
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// formatToolPath quotes unprintable paths and leading quotes so each name
// occupies one output line and quoted names remain unambiguous.
func formatToolPath(p string) string {
	if !utf8.ValidString(p) || strings.HasPrefix(p, `"`) || strings.IndexFunc(p, func(r rune) bool { return !unicode.IsPrint(r) }) >= 0 {
		return strconv.Quote(p)
	}
	return p
}
