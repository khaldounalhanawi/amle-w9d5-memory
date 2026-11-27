STATUS_PAGE_DOMAIN = "status.mollie.com"

WEB_FETCH_TOOL = {
	"type": "web_fetch_20250910",
	"name": "web_fetch",
	"max_uses": 3,
	"allowed_domains": [STATUS_PAGE_DOMAIN],
}

CODE_EXECUTION_TOOL = {
	"type": "code_execution_20250825",
	"name": "code_execution",
}

SERVER_TOOLS = [WEB_FETCH_TOOL, CODE_EXECUTION_TOOL]
