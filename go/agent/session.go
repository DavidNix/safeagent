package agent

import (
	"context"
	"sync"
)

// SessionBusyError reports that a Session.Run call overlapped with another
// in-flight call on the same session.
type SessionBusyError struct{}

func (e *SessionBusyError) Error() string {
	return "session is busy; another run is already in progress"
}

// Session owns the effective conversation history for repeated calls against a
// single agent. It binds exactly one agent and treats each Run input as an
// ordinary user turn. The first input is therefore both the goal and the first
// user message.
type Session struct {
	runner *Runner
	agent  *Agent

	mu      sync.Mutex
	busy    bool
	history []Item
}

// NewSession returns a session bound to agent, backed by r. It owns no
// committed history until the first successful run.
func (r *Runner) NewSession(agent *Agent) *Session {
	return &Session{runner: r, agent: agent}
}

// Run executes agent with input as a user turn appended to the session's
// committed history. On success it commits the resulting effective history. A
// concurrent in-flight call on the same session returns a *SessionBusyError,
// and failed or cancelled runs leave the committed history unchanged.
func (s *Session) Run(ctx context.Context, input string) (*RunResult, error) {
	if !s.begin() {
		return nil, &SessionBusyError{}
	}
	defer s.end()

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	history := s.snapshot()
	history = append(history, UserMessage(input))

	result, err := s.runner.RunItems(ctx, s.agent, history)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.commit(result.History)
	return result, nil
}

// History returns a defensive copy of the session's committed effective
// history. It is safe to call before the first run.
func (s *Session) History() []Item {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]Item(nil), s.history...)
}

func (s *Session) begin() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.busy {
		return false
	}
	s.busy = true
	return true
}

func (s *Session) end() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.busy = false
}

func (s *Session) snapshot() []Item {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]Item(nil), s.history...)
}

func (s *Session) commit(history []Item) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.history = append([]Item(nil), history...)
}
