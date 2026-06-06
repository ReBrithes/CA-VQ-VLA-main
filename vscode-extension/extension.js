const vscode = require('vscode');
const cp = require('child_process');
const path = require('path');

/**
 * Activate the extension.
 * Opens a Webview that behaves like a small chat UI and calls the local CLI script.
 */
function activate(context) {
  const disposable = vscode.commands.registerCommand('vlaCodex.openChat', function () {
    const panel = vscode.window.createWebviewPanel('vlaCodexChat', 'VLA Codex Chat', vscode.ViewColumn.One, {
      enableScripts: true,
    });

    panel.webview.html = getWebviewContent();

    panel.webview.onDidReceiveMessage(async (message) => {
      if (message.type === 'prompt') {
        const prompt = message.prompt || '';
        const config = vscode.workspace.getConfiguration('vlaCodex');
        const python = config.get('pythonPath') || 'python3';

        // Resolve script path in workspace
        const workspaceFolders = vscode.workspace.workspaceFolders || [];
        if (workspaceFolders.length === 0) {
          vscode.window.showErrorMessage('Open a workspace to use VLA Codex Chat.');
          return;
        }
        const workspaceRoot = workspaceFolders[0].uri.fsPath;
        const scriptPath = path.join(workspaceRoot, 'vla-scripts', 'generate_with_codex.py');

        vscode.window.withProgress({ location: vscode.ProgressLocation.Notification, title: 'Calling Codex...' }, () => {
          return new Promise((resolve) => {
            const proc = cp.spawn(python, [scriptPath, '--prompt', prompt], { cwd: workspaceRoot });
            proc.stdout.on('data', (data) => {
              panel.webview.postMessage({ type: 'result', result: data.toString() });
            });
            proc.stderr.on('data', (data) => {
              panel.webview.postMessage({ type: 'error', error: data.toString() });
            });
            proc.on('close', (code) => {
              resolve();
            });
          });
        });
      }
    }, undefined, context.subscriptions);
  });

  context.subscriptions.push(disposable);
}

function getWebviewContent() {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VLA Codex Chat</title>
  <style>
    body { font-family: var(--vscode-editor-font-family); margin: 10px; }
    textarea { width: 100%; font-family: monospace; }
    pre { background: var(--vscode-editor-background); color: var(--vscode-editor-foreground); padding: 8px; border-radius: 4px; }
  </style>
</head>
<body>
  <div>
    <textarea id="prompt" rows="6" placeholder="Enter prompt for Codex..."></textarea>
    <div>
      <button id="send">Send</button>
    </div>
    <h3>Output</h3>
    <pre id="output"></pre>
  </div>
  <script>
    const vscode = acquireVsCodeApi();
    document.getElementById('send').addEventListener('click', () => {
      const prompt = document.getElementById('prompt').value;
      document.getElementById('output').textContent = '';
      vscode.postMessage({ type: 'prompt', prompt });
    });
    window.addEventListener('message', event => {
      const msg = event.data;
      if (msg.type === 'result') {
        const out = document.getElementById('output');
        out.textContent += msg.result;
      }
      if (msg.type === 'error') {
        const out = document.getElementById('output');
        out.textContent += '\n[ERR] ' + msg.error;
      }
    });
  </script>
</body>
</html>`;
}

function deactivate() {}

module.exports = { activate, deactivate };
