// main.js - Create Daytona sandbox and run parser
require('dotenv').config();
const axios = require('axios');
const fs = require('fs');

const DAYTONA_API_URL = process.env.DAYTONA_API_URL || 'https://api.daytona.io/v1';
const DAYTONA_API_KEY = process.env.DAYTONA_API_KEY;

if (!DAYTONA_API_KEY) {
  console.error('❌ DAYTONA_API_KEY not found in .env file!');
  console.log('\nAdd this to your .env file:');
  console.log('DAYTONA_API_URL=https://api.daytona.io/v1');
  console.log('DAYTONA_API_KEY=your_key_here');
  process.exit(1);
}

const api = axios.create({
  baseURL: DAYTONA_API_URL,
  headers: {
    'Authorization': `Bearer ${DAYTONA_API_KEY}`,
    'Content-Type': 'application/json'
  }
});

// The parser script that will be uploaded to the sandbox
const PARSER_SCRIPT = `
// sandbox-parser.js - Runs inside Daytona sandbox
const Parser = require('tree-sitter');
const TypeScript = require('tree-sitter-typescript').typescript;
const Python = require('tree-sitter-python');
const fs = require('fs');
const path = require('path');

class SandboxParser {
  constructor(workspacePath = '/workspace') {
    this.workspacePath = workspacePath;
    this.tsParser = new Parser();
    this.tsParser.setLanguage(TypeScript);

    this.pyParser = new Parser();
    this.pyParser.setLanguage(Python);
  }

  parseRepository() {
    console.log(\`🔍 Scanning workspace: \${this.workspacePath}\\n\`);

    const files = this.findSourceFiles();
    console.log(\`📁 Found \${files.length} code files\\n\`);

    const results = {
      total_files: files.length,
      parsed_files: 0,
      failed_files: 0,
      total_symbols: 0,
      symbols_by_type: {},
      files: []
    };

    files.forEach(file => {
      const parseResult = this.parseFile(file);

      if (parseResult.success) {
        results.parsed_files++;
        results.total_symbols += parseResult.symbols.length;
        results.files.push(parseResult);

        parseResult.symbols.forEach(s => {
          results.symbols_by_type[s.type] = (results.symbols_by_type[s.type] || 0) + 1;
        });

        console.log(\`✅ \${path.relative(this.workspacePath, file)}: \${parseResult.symbols.length} symbols\`);
      } else {
        results.failed_files++;
        console.log(\`❌ \${path.relative(this.workspacePath, file)}: \${parseResult.error}\`);
      }
    });

    return results;
  }

  findSourceFiles() {
    const files = [];
    const extensions = ['.ts', '.tsx', '.js', '.jsx', '.py'];
    const excludeDirs = ['node_modules', 'dist', '.next', '.git', 'venv', '__pycache__'];

    const scan = (dir) => {
      try {
        const items = fs.readdirSync(dir);

        items.forEach(item => {
          const fullPath = path.join(dir, item);
          const stat = fs.statSync(fullPath);

          if (stat.isDirectory()) {
            if (!excludeDirs.includes(item)) {
              scan(fullPath);
            }
          } else if (stat.isFile()) {
            const ext = path.extname(item);
            if (extensions.includes(ext)) {
              files.push(fullPath);
            }
          }
        });
      } catch (error) {
        console.error(\`Error scanning \${dir}:\`, error.message);
      }
    };

    scan(this.workspacePath);
    return files;
  }

  parseFile(filePath) {
    try {
      const code = fs.readFileSync(filePath, 'utf8');
      const ext = path.extname(filePath);

      const parser = ['.py'].includes(ext) ? this.pyParser : this.tsParser;
      const tree = parser.parse(code);

      const symbols = this.extractSymbols(tree.rootNode, filePath);

      return {
        file: filePath,
        symbols: symbols,
        line_count: code.split('\\n').length,
        success: true
      };
    } catch (error) {
      return {
        file: filePath,
        error: error.message,
        success: false
      };
    }
  }

  extractSymbols(node, filePath) {
    const symbols = [];

    const visit = (n) => {
      const symbolTypes = [
        'function_declaration',
        'class_declaration',
        'method_definition',
        'arrow_function',
        'function_definition'
      ];

      if (symbolTypes.includes(n.type)) {
        const nameNode = n.childForFieldName('name');
        if (nameNode) {
          symbols.push({
            id: \`\${filePath}:\${n.startPosition.row}:\${nameNode.text}\`,
            name: nameNode.text,
            type: n.type,
            range: {
              start: { line: n.startPosition.row + 1, col: n.startPosition.column },
              end: { line: n.endPosition.row + 1, col: n.endPosition.column }
            },
            file: filePath
          });
        }
      }

      n.children.forEach(child => visit(child));
    };

    visit(node);
    return symbols;
  }
}

const parser = new SandboxParser(process.argv[2] || '/workspace');
const results = parser.parseRepository();

console.log('\\n📊 SUMMARY:');
console.log('════════════════════════════════════════');
console.log(\`Total Files:     \${results.total_files}\`);
console.log(\`Parsed:          \${results.parsed_files}\`);
console.log(\`Failed:          \${results.failed_files}\`);
console.log(\`Total Symbols:   \${results.total_symbols}\`);
console.log('\\nSymbols by Type:');
Object.entries(results.symbols_by_type).forEach(([type, count]) => {
  console.log(\`  \${type.padEnd(25)} \${count}\`);
});

const os = require('os');
const outputPath = path.join(os.homedir(), 'parsing-results.json');
fs.writeFileSync(outputPath, JSON.stringify(results, null, 2));
console.log(\`\\n💾 Results saved to: \${outputPath}\`);
`;

async function createSandbox(repoUrl, branch = 'main') {
  console.log('🚀 Creating sandbox...');
  console.log(\`   Repo: ${repoUrl}\`);
  console.log(\`   Branch: ${branch}\\n\`);

  try {
    const response = await api.post('/workspaces', {
      name: \`parser-test-${Date.now()}\`,
      repository: {
        url: repoUrl,
        branch: branch
      },
      image: 'node:20'
    });

    console.log('✅ Sandbox created!');
    console.log(\`   ID: ${response.data.id}\`);
    console.log(\`   Status: ${response.data.status}\\n\`);

    return response.data.id;
  } catch (error) {
    console.error('❌ Failed to create sandbox:', error.response?.data || error.message);
    throw error;
  }
}

async function waitForSandbox(sandboxId, maxWait = 120) {
  console.log('⏳ Waiting for sandbox to be ready...');

  for (let i = 0; i < maxWait; i++) {
    try {
      const response = await api.get(\`/workspaces/${sandboxId}\`);
      const status = response.data.status;

      process.stdout.write(\`\\r   Status: ${status}...\`);

      if (status === 'RUNNING') {
        console.log('\\n✅ Sandbox is ready!\\n');
        return true;
      }

      await new Promise(resolve => setTimeout(resolve, 2000));
    } catch (error) {
      console.error('\\n❌ Error checking status:', error.message);
      return false;
    }
  }

  console.log('\\n⚠️  Timeout waiting for sandbox');
  return false;
}

async function installTreeSitter(sandboxId) {
  console.log('📦 Installing Tree-sitter...');

  try {
    const response = await api.post(\`/workspaces/${sandboxId}/exec\`, {
      command: 'npm install tree-sitter@0.21.1 tree-sitter-typescript@0.21.1 tree-sitter-python@0.21.0'
    });

    console.log('✅ Tree-sitter installed!\\n');
    return true;
  } catch (error) {
    console.error('❌ Failed to install:', error.response?.data || error.message);
    return false;
  }
}

async function uploadParser(sandboxId) {
  console.log('📤 Uploading parser script...');

  try {
    await api.post(\`/workspaces/${sandboxId}/files\`, {
      path: '/workspace/sandbox-parser.js',
      content: PARSER_SCRIPT
    });

    console.log('✅ Parser uploaded!\\n');
    return true;
  } catch (error) {
    console.error('❌ Failed to upload:', error.response?.data || error.message);
    return false;
  }
}

async function runParser(sandboxId) {
  console.log('🔍 Running parser...\\n');
  console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\\n');

  try {
    const response = await api.post(\`/workspaces/${sandboxId}/exec\`, {
      command: 'node /workspace/sandbox-parser.js'
    });

    // Show output
    console.log(response.data.stdout);

    if (response.data.stderr) {
      console.error('STDERR:', response.data.stderr);
    }

    console.log('\\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\\n');
    console.log('✅ Parsing complete!\\n');

    return true;
  } catch (error) {
    console.error('❌ Failed to run parser:', error.response?.data || error.message);
    return false;
  }
}

async function downloadResults(sandboxId) {
  console.log('💾 Downloading results...');

  try {
    const response = await api.get(\`/workspaces/${sandboxId}/files\`, {
      params: { path: '/workspace/parsing-results.json' }
    });

    fs.writeFileSync('./parsing-results.json', JSON.stringify(response.data, null, 2));
    console.log('✅ Results saved to: parsing-results.json\\n');

    // Show summary
    const results = response.data;
    console.log('📊 Summary:');
    console.log(\`   Files parsed: ${results.parsed_files}\`);
    console.log(\`   Total symbols: ${results.total_symbols}\`);
    console.log('\\n   Symbols by type:');
    Object.entries(results.symbols_by_type || {}).forEach(([type, count]) => {
      console.log(\`     ${type}: ${count}\`);
    });

    return true;
  } catch (error) {
    console.error('❌ Failed to download results:', error.message);
    return false;
  }
}

async function cleanup(sandboxId) {
  console.log('\\n🗑️  Cleaning up...');

  try {
    await api.delete(\`/workspaces/${sandboxId}\`);
    console.log('✅ Sandbox deleted\\n');
  } catch (error) {
    console.error('⚠️  Failed to delete sandbox:', error.message);
    console.log(\`   You can delete it manually: ${sandboxId}\\n\`);
  }
}

// Main workflow
async function main() {
  console.log('\\n╔════════════════════════════════════════════╗');
  console.log('║   Daytona Sandbox Parser Runner           ║');
  console.log('╚════════════════════════════════════════════╝\\n');

  const repoUrl = process.argv[2] || 'https://github.com/vercel/next.js';
  const branch = process.argv[3] || 'canary';

  let sandboxId;

  try {
    // Step 1: Create sandbox
    sandboxId = await createSandbox(repoUrl, branch);

    // Step 2: Wait for it to be ready
    const ready = await waitForSandbox(sandboxId);
    if (!ready) {
      console.error('❌ Sandbox not ready, aborting');
      return;
    }

    // Step 3: Install Tree-sitter
    await installTreeSitter(sandboxId);

    // Step 4: Upload parser
    await uploadParser(sandboxId);

    // Step 5: Run parser
    await runParser(sandboxId);

    // Step 6: Download results
    await downloadResults(sandboxId);

    console.log('\\n✅ All done! Check parsing-results.json for details.\\n');

  } catch (error) {
    console.error('\\n❌ Error:', error.message);
  } finally {
    // Step 7: Cleanup
    if (sandboxId) {
      const shouldCleanup = process.argv.includes('--keep') ? false : true;

      if (shouldCleanup) {
        await cleanup(sandboxId);
      } else {
        console.log(\`\\n💡 Sandbox kept alive: ${sandboxId}\`);
        console.log('   Delete manually when done.\\n');
      }
    }
  }
}

// Run it!
main().catch(console.error);
