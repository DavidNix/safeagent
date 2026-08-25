default: help

.PHONY: default help
help: ## Print this help message
	@echo "Available make commands:"; grep -h -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

.PHONY: fmt
fmt: ## Run formatters
	go tool goimports -w .
	go fix ./...

.PHONY: vet
vet: fmt ## Run formatters and linters
	golangci-lint run ./...

.PHONY: test
test: ## Run all tests
	go test -mod=readonly -race -cover -short -timeout=60s ./...

.PHONY: eval
eval: ## Run the opt-in live compaction eval (needs SAFEAGENT_RUN_EVALS=1 and OPENROUTER_API_KEY)
	@test "$${SAFEAGENT_RUN_EVALS:-}" = "1" || { echo "error: SAFEAGENT_RUN_EVALS must be set to exactly 1 to run the live eval"; exit 1; }
	@test -n "$${OPENROUTER_API_KEY:-}" || { echo "error: OPENROUTER_API_KEY must be set and non-empty to run the live eval"; exit 1; }
	go test -mod=readonly -race -count=1 -run '^TestSession_RunEval$$' -v -timeout=45m ./agent
