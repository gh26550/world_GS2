"""Refactoring contracts: original algorithms and default dispatch stay unchanged."""
import ast
import argparse
import copy
import importlib
import json
import os
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]

def definition(source,name):
    return next(n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)

class WithoutImports(ast.NodeTransformer):
    def visit_Import(self,node):return None
    def visit_ImportFrom(self,node):return None

class EntrypointCleanupTest(unittest.TestCase):
    def test_shared_helpers_are_exact_copies(self):
        report=json.loads((ROOT/'reorganization.json').read_text())
        with zipfile.ZipFile(ROOT/report['preserved_snapshot']) as snapshot:
            for target,item in report['extracted_helpers'].items():
                before=definition(snapshot.read(item['source']).decode(),item['symbol'])
                after=definition((ROOT/target).read_text(),item['symbol'])
                self.assertEqual(ast.dump(before),ast.dump(after),target)

    def test_mesh_and_gs_algorithms_unchanged_except_import_locations(self):
        files=['worldgs/learned_scene.py','worldgs/front_alignment.py','worldgs/multicontact_grounding.py','worldgs/attachment_placement.py','worldgs/image_room.py','worldgs/object_cameras.py','worldgs3/train_surface_v2.py','worldgs3/coherent_reference.py','worldgs3/observed_detail_v2.py','worldgs3/shared_surface.py','worldgs3/adaptive_surface_v2.py','worldgs3/unity_export.py']
        with zipfile.ZipFile(ROOT/'archive/before_entrypoint_cleanup.zip') as snapshot:
            for name in files:
                original=snapshot.read(name).decode();current=(ROOT/name).read_text()
                # Later input-validation features may extend orchestration;
                # the actual mesh assembly algorithm must remain the same.
                symbol='assemble' if name=='worldgs/learned_scene.py' else 'projection' if name=='worldgs/front_alignment.py' else None
                before=WithoutImports().visit(definition(original,symbol) if symbol else ast.parse(original))
                after=WithoutImports().visit(definition(current,symbol) if symbol else ast.parse(current))
                self.assertEqual(ast.dump(before),ast.dump(after),name)

    def test_default_launcher_arguments_and_environment_unchanged(self):
        from worldgs3 import defaults,launcher
        old=types.ModuleType('previous_launcher');old.__file__=str(ROOT/'generate_scene.py')
        with zipfile.ZipFile(ROOT/'archive/before_entrypoint_cleanup.zip') as snapshot:
            with patch.dict(sys.modules,{'config':defaults}):exec(snapshot.read('generate_scene.py'),old.__dict__)
        records=[]
        for module in [old,launcher]:
            captured=[]
            with patch.dict(os.environ,{'WORLDGS3_PYTHON':sys.executable}),patch.object(sys,'argv',['entry','--prompt','A classroom.','--output','runs/test','--teachers','200','--seed','22031']),patch('subprocess.run',return_value=types.SimpleNamespace(returncode=0,stdout='12.0\n')),patch('subprocess.call',side_effect=lambda *a,**k:captured.append((a,k)) or 0):
                self.assertEqual(module.main(),0)
            records.append(captured)
        self.assertEqual(records[0],records[1])

    def test_orchestrator_prepares_then_launches_same_shared_generation(self):
        from worldgs3.orchestrator import run
        with tempfile.TemporaryDirectory() as tmp:
            args=argparse.Namespace(output=str(Path(tmp)/'result'),teachers=200,steps=4000,resume=False,prepare_only=False,train_only=False)
            with patch('worldgs3.pipeline.run') as proposals,patch('subprocess.run') as child,patch('worldgs3.observation_integrity.require_shared_observations') as integrity:
                run(args)
            prepared=proposals.call_args.args[0]
            self.assertTrue(prepared.prepare_only and prepared.proposal_only)
            self.assertEqual(prepared.teachers,200)
            self.assertEqual(child.call_args.args[0],[sys.executable,'-m','worldgs3.shared_generation','--proposals',args.output+'_proposals','--output',args.output,'--teachers','200','--steps','4000'])
            integrity.assert_called_once_with(args.output)

    def test_generation_implementation_has_no_changed_body(self):
        with zipfile.ZipFile(ROOT/'archive/before_entrypoint_cleanup.zip') as snapshot:
            self.assertEqual(ast.dump(definition(snapshot.read('generate_shared_scene.py').decode(),'main')),ast.dump(definition((ROOT/'worldgs3/shared_generation.py').read_text(),'main')))
            self.assertEqual(ast.dump(definition(snapshot.read('worldgs/local_room.py').decode(),'create_local_proxy')),ast.dump(definition((ROOT/'worldgs/local_room.py').read_text(),'create_local_proxy')))
            before=definition(snapshot.read('worldgs3/pipeline.py').decode(),'run')
            after=definition((ROOT/'worldgs3/pipeline.py').read_text(),'run')
            boundary=next(i for i,n in enumerate(before.body) if isinstance(n,ast.If) and isinstance(n.test,ast.Attribute) and n.test.attr=='reuse_teachers')
            original_prefix=WithoutImports().visit(ast.Module(body=before.body[:boundary],type_ignores=[]))
            current_prefix=WithoutImports().visit(ast.Module(body=after.body[:-1],type_ignores=[]))
            self.assertEqual(ast.dump(original_prefix),ast.dump(current_prefix))

    def test_single_top_level_execution_entry(self):
        executable=[]
        for p in ROOT.glob('*.py'):
            if '__main__' in p.read_text():executable.append(p.name)
        self.assertEqual(executable,['run_local.py'])
        self.assertFalse((ROOT/'generate_scene.py').exists())

    def test_windows_uses_same_entrypoint_and_configured_linux_root(self):
        import run_local
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'local_environment.json').write_text(json.dumps(dict(wsl_distribution='Ubuntu-22.04',linux_export_root='/home/dpc7/world_GS2-main')))
            args=['--prompt','A classroom.','--output','runs/example']
            with patch.object(run_local,'ROOT',p),patch.object(run_local,'verify_export'),patch.object(sys,'argv',['run_local.py',*args]),patch.object(os,'name','nt'),patch('subprocess.call',return_value=0) as child:
                self.assertEqual(run_local.main(),0)
            self.assertEqual(child.call_args.args[0],['wsl.exe','-d','Ubuntu-22.04','--','python3','-u','/home/dpc7/world_GS2-main/run_local.py',*args])

    def test_unified_dispatch_for_generation_and_maintenance(self):
        import run_local
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);backend=p/'backend';backend.mkdir();depth=p/'depth';depth.mkdir()
            (p/'local_environment.json').write_text(json.dumps(dict(model_python=sys.executable,backend_root=str(backend),depth_source=str(depth),sam3_python=sys.executable,sam3d_python=sys.executable,comfy_python=sys.executable,blender='/unused',placement_method='joint_v1',placement_seconds=30)))
            (p/'presets.json').write_text('{"prompts":{}}')
            for action,expected in [('generate','worldgs3.launcher'),('rebuild-mesh','tools.regenerate_mesh'),('review','worldgs3.camera_review'),('export-unity','worldgs3.unity_export'),('verify-result','tools.verify_shared_scene')]:
                with patch.object(run_local,'ROOT',p),patch.object(run_local,'verify_export'),patch.object(sys,'argv',['run_local.py','--action',action,'--output','runs/x','--seed','22031']),patch('subprocess.call',return_value=0) as child:
                    self.assertEqual(run_local.main(),0)
                command=child.call_args.args[0]
                self.assertEqual(command[command.index('-m')+1],expected)
                self.assertEqual(child.call_args.kwargs['cwd'],p)

if __name__=='__main__':unittest.main()
