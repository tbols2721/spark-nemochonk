"""Bounded tracked-text source check. No secrets are printed. Not a full scanner."""
import ast
import subprocess
from pathlib import Path
import re
import sys

SIGNATURES = {
    'private key': r'-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----',
    'GitHub token': r'(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})',
    'AWS access key ID': r'(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])',
    'Google API key': r'AIza[A-Za-z0-9_-]{35}',
    'Slack token': r'xox[baprs]-[0-9A-Za-z-]{20,}',
    'OpenAI project key': r'(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-)[A-Za-z0-9_-]{30,}',
    'credential-bearing URL': r'https?://[^\s/@:]+:[^\s/@]+@',
}
ROOTS = {'.github', 'tests', 'spark_muse', 'spark_nemochonk'}
ROOT_FILES = {'.gitignore','README.md','AGENTS.md','BENCHMARK.md','PIPELINE.md'}
MAX_BYTES=256*1024

def labels(text):
    return [label for label,pattern in SIGNATURES.items() if re.search(pattern,text)]

def main():
    assert labels('gh'+'p_'+'A'*36) == ['GitHub token']
    assert labels('-----BEGIN '+'PRIVATE KEY-----') == ['private key']
    assert labels('https'+ '://synthetic-user:synthetic-password@localhost') == ['credential-bearing URL']
    assert not labels('EXAMPLE_TOKEN')
    tracked=subprocess.check_output(['git','ls-files','-z']).decode().rstrip('\0').split('\0')
    failures=[]
    for name in tracked:
        path=Path(name)
        if not name or path.is_absolute() or '..' in path.parts or path.is_symlink() or (name not in ROOT_FILES and (path.parts[0] not in ROOTS or path.suffix not in {'.py','.yml','.md'})):
            failures.append('Unexpected or unsafe tracked path; name withheld');continue
        if path.stat().st_size>MAX_BYTES:
            failures.append(f'{name}: exceeds source-only size limit');continue
        try:text=path.read_text(encoding='utf-8')
        except UnicodeError:failures.append(f'{name}: not UTF-8 text');continue
        for label in labels(text):failures.append(f'{name}: possible {label}; value withheld')
        if path.suffix=='.py':
            try:ast.parse(text,filename=name)
            except SyntaxError:failures.append(f'{name}: invalid Python syntax')
    if failures:
        print('\n'.join(failures),file=sys.stderr);return 1
    print(f'Checked {len(tracked)} tracked source files; known credential-pattern check passed (not a comprehensive scan).')
    return 0

if __name__=='__main__':raise SystemExit(main())
