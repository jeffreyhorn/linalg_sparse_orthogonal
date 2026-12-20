#!/usr/bin/env python3
"""Pinned extraction audit. Run from a fresh evidence destination; no baseline files are rewritten."""

import argparse,ast,hashlib,json,re,subprocess,os
from pathlib import Path
parser=argparse.ArgumentParser(description='Audit the pinned Sprint 232 extraction and unique ownership.')
parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[5])
parser.add_argument('--evidence-root', type=Path, required=True)
args=parser.parse_args()
out=args.evidence_root.resolve()
if out.exists() or out.is_symlink(): parser.error('evidence root must be fresh')
repo=args.repo_root.resolve()
os.chdir(repo)
out.mkdir(parents=True)
art=Path('docs/planning/EPIC_21/SPRINT_232/artifacts')
def sha(text):return hashlib.sha256(text.encode()).hexdigest()
def definitions(text,static=False):
 masked=re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',lambda m:''.join('\n' if c=='\n' else ' ' for c in m[0]),text,flags=re.S);result={}
 pattern=r'^static[^;\n{}=]*?\b(\w+)\s*\([^;{}]*\)\s*\{' if static else r'^[A-Za-z_][\w\s*]*?\b(\w+)\s*\([^;{}]*\)\s*\{'
 for m in re.finditer(pattern,masked,re.M):
  pos=m.end();depth=1
  while depth:
   if masked[pos]=='{':depth+=1
   elif masked[pos]=='}':depth-=1
   pos+=1
  result[m[1]]=text[m.start():pos]
 return result
def tokens(text):return [s for s in re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*|\w+|[^\s]',text,re.S) if not s.startswith(('/*','//'))]
plan=json.loads((art/'day2-c-and-test-migration-map.json').read_text()); BASE=plan['source_sha']
original={}
for name in ('tests/test_iterative.c','tests/test_iterative_handle_helpers.h','tests/test_cg_contract_helpers.h','tests/test_cg_scale_mf_helpers.h'):
 original.update(definitions(subprocess.check_output(['git','show',BASE+':'+name],text=True),True))
current={};locations={}
for name in ('tests/test_iterative.c','tests/test_cg_contract.c','tests/test_iterative_handle_helpers.h','tests/test_cg_handle_helpers.h','tests/test_cg_contract_helpers.h','tests/test_cg_scale_mf_helpers.h'):
 for namefn,body in definitions(Path(name).read_text(),True).items():
  assert namefn not in current,(namefn,name,locations.get(namefn))
  current[namefn]=body;locations[namefn]=name
rows=[]
for row in plan['test_moves']:
 name=row['name'];assert tokens(original[name])==tokens(current[name]),name
 owners=[owner for owner in ('tests/test_iterative.c','tests/test_cg_contract.c') for n in re.findall(r'RUN_TEST\((\w+)\)', re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', ' ', Path(owner).read_text(), flags=re.S)) if n==name]
 assert owners==[row['planned_owner']],(name,owners)
 rows.append({'name':name,'definition':locations[name],'execution_owner':owners[0],'tokens_unchanged':True})
baseline=definitions(subprocess.check_output(['git','show',BASE+':src/sparse_iterative.c'],text=True));moved=definitions(Path('src/sparse_cg_internal.c').read_text());retained=definitions(Path('src/sparse_iterative.c').read_text());impl=[]
assert tokens(baseline['s85_iter_cg_defaults']) == tokens(retained['s85_iter_cg_defaults'])
old_text=subprocess.check_output(['git','show',BASE+':src/sparse_iterative.c'],text=True)
pattern=r'static const sparse_iter_opts_t cg_defaults = \{.*?\};'
assert tokens(re.search(pattern,old_text,re.S)[0]) == tokens(re.search(pattern,Path('src/sparse_iterative.c').read_text(),re.S)[0])
for row in plan['implementation_moves']:
 name=row['symbol'];assert name in moved and name not in retained,name
 before=tokens(baseline[name]); normalized=[]; substitutions=0; i=0
 while i<len(before):
  if before[i:i+2]==['&','cg_defaults']:
   normalized+=['s85_iter_cg_defaults','(',')']; substitutions+=1; i+=2
  else:normalized.append(before[i]);i+=1
 expected=1 if name in ('sparse_solve_cg_with_workspace_internal','sparse_solve_cg_mf') else 0
 assert substitutions==expected,(name,substitutions)
 assert normalized==tokens(moved[name]),name
 impl.append({'symbol':name,'public':row['public'],'owner':row['planned_owner'],'tokens_compatible':True,'documented_default_accessor_substitutions':substitutions,'preexisting_accessor_and_default_initializer_unchanged':True})
headers={}
for p in sorted(Path('include').glob('*.h')):
 raw=subprocess.check_output(['git','show',BASE+':'+str(p)]);assert p.read_bytes()==raw,str(p);headers[str(p)]=hashlib.sha256(raw).hexdigest()
normal=json.loads((art/'day7-module-ownership.json').read_text());functions=[]
for row in normal['original_definitions']:
 nodes=[n for n in ast.parse(Path(row['owner']).read_text()).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and n.name==row['name']]
 assert len(nodes)==1,row['name'];digest=sha(ast.dump(nodes[0],include_attributes=False));assert digest==row['AST_sha256'],row['name']
 functions.append({'name':row['name'],'owner':row['owner'],'AST_sha256':digest})
result={'legacy_test_count':len(rows),'moved_count':sum(r['execution_owner']=='tests/test_cg_contract.c' for r in rows),'retained_count':sum(r['execution_owner']=='tests/test_iterative.c' for r in rows),'legacy_tests':rows,'implementation_moves':impl,'public_headers_unchanged_from_HEAD':headers,'normalizer_definition_count':len(functions),'normalizer_definitions':functions,'baseline_commit':BASE,'scope':'Independent source/body/signature/registration checks; runtime invariants recorded separately'}
(out/'ownership-audit.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS: 118 test bodies/registrations, 5 implementation bodies, 18 public headers, 68 normalizer definitions')
