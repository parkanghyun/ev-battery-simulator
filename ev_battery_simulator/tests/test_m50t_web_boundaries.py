"""Model changes must not reuse E78 SOC rules, ledgers or browser drafts."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import control_panel
from evsim import backend
from evsim.config import ConfigError, ROOT, read_config
from evsim.history import HistoryStore
from evsim.state_initialization import dfn_pack_from_current_history


class M50TWebBoundaryTests(unittest.TestCase):
    def test_m50t_rejects_e78_past_current_initialization_before_using_soc_map(self):
        config = read_config(ROOT / "configs/m50t_dfn.json")
        with self.assertRaisesRegex(ConfigError, "E78 78Ah.*not supported for M50T"):
            dfn_pack_from_current_history(config, [], 60, progress=lambda _: None)

    def test_browser_namespace_separates_m50t_without_deleting_legacy_values(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node is unavailable")
        source = (ROOT / "ui/fleet.js").read_text(encoding="utf-8")
        prefix = source.split("  let previewTimer", 1)[0]
        code = """
const vm = require('vm');
const run = model => {
  const context = {location:{host:'127.0.0.1:8766',pathname:'/'},document:{
    querySelector: selector => selector === '#conditions' ? {} :
      {content:selector.includes('battery-model') ? model : 'token'},
    getElementById: () => null}};
  vm.runInNewContext(SOURCE + '\\n globalThis.keys={storageKey,legacyStorageKey,studioPreferencesKey};})();',context);
  return context.keys;
};
console.log(JSON.stringify({legacy:run(''),m50t:run('M50T_COMPOSITE_DFN_RESEARCH')}));
""".replace("SOURCE", json.dumps(prefix))
        result = subprocess.run([node, "-e", code], check=True, capture_output=True, text=True)
        keys = json.loads(result.stdout)
        self.assertEqual(keys["legacy"]["studioPreferencesKey"], "evsim-studio:127.0.0.1:8766")
        for name in keys["legacy"]:
            self.assertNotEqual(keys["legacy"][name], keys["m50t"][name])
            self.assertTrue(keys["m50t"][name].endswith(":M50T_COMPOSITE_DFN_RESEARCH"))
        self.assertNotIn("localStorage.removeItem", source)

    def test_default_inventory_reads_m50t_ledger_and_preserves_old_file(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            history = root / "history"
            history.mkdir()
            old = history / "dfn_batteries.sqlite3"
            old.write_bytes(b"preserved-E78-checkpoints")
            store = HistoryStore(history / "m50t_dfn_batteries.sqlite3")
            store.open_session("m50t_new", {"model":"test-M50T"}, {"physical_state":"saved"})
            with patch.object(backend, "ROOT", root):
                records = control_panel.App().batteries()
            self.assertEqual([r["battery_id"] for r in records], ["m50t_new"])
            self.assertEqual(old.read_bytes(), b"preserved-E78-checkpoints")
            self.assertNotIn("snapshot", records[0])

    def test_latest_fleet_skips_e78_and_unlabelled_results_without_modifying_them(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            saved={}
            for job,model in (("20261105_000000_aaaaaa","M50T_COMPOSITE_DFN_RESEARCH"),
                              ("20261105_010000_bbbbbb","TUM_ID3_E78_DFN"),
                              ("20261105_020000_cccccc",None)):
                base=root/"runs"/job
                (base/"result").mkdir(parents=True)
                (base/"request.json").write_text('{"kind":"fleet_request"}',encoding="utf-8")
                value=dict(kind="fleet_result",vehicles=[])
                if model:value["parameter_set"]=model
                path=base/"result/manifest.json"
                path.write_text(json.dumps(value),encoding="utf-8")
                saved[path]=path.read_bytes()
            with patch.object(control_panel,"ROOT",root):
                latest=control_panel.App().latest_fleet()
            self.assertEqual(latest["job_id"],"20261105_000000_aaaaaa")
            self.assertTrue(all(path.read_bytes()==content for path,content in saved.items()))


if __name__ == "__main__":
    unittest.main()
