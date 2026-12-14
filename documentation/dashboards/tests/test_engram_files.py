"""The Python readers on Engram model files (architecture format v14 with an
`engram` branch, lineage schema 8), made by the app: `--new-model` from an
architecture file that leaves the hash seed out, and a graft that adds Engram to a
plain model (`app_files.engram_files()`).

The Engram rules themselves (validation, the hash layout, seed derivation, the v13
gate, graft) are the app's and are tested in Swift (EngramConfigurationTests,
EngramSeedTests, EngramPersistenceTests). These check that dcm_arch, dcm_lineage and
the checkpoint inventory read what the app describes for such a file, unchanged,
and surface the app's refusal of a malformed one.

Run: python3 -m unittest discover -s documentation/dashboards/tests
Needs a built DrewsChessMachine binary ($DCM_BINARY, else the newest DerivedData
build); without it every test here skips.
"""
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "documentation", "dashboards"))
sys.path.insert(0, HERE)
import app_files  # noqa: E402
import ckpt_inventory  # noqa: E402
import dcm_arch  # noqa: E402
import dcm_lineage  # noqa: E402

# ENGRAM_BRANCH's heads: (rows, width).
HEADS = [(256, 4), (128, 2)]
TABLE_ELEMENTS = sum(rows * width for rows, width in HEADS)
# The tiny model's block has 8 channels; the value and key projections are 1x1
# convolutions from the joined rows (sum of widths) to them.
TRUNK_CHANNELS = 8
PROJECTION_ELEMENTS = 2 * TRUNK_CHANNELS * sum(width for _, width in HEADS)


def tearDownModule():
    app_files.remove_base()


class DescribeTests(unittest.TestCase):
    """Protects: `dcm_arch.describe` hands back the app's Engram description of a
    model file — the branch as written with its hash seed resolved, the bit layout,
    the table tensors and the parameter count with the tables in it. Fails if: the
    reader drops or reshapes the `engram` block or `engram_layout`, or a model file
    is written without its hash seed."""

    def test_the_minted_file_states_the_branch_and_a_resolved_hash_seed(self):
        description = dcm_arch.describe(app_files.engram_files()["minted"])
        # A minted file states the writing build's format; the branch list
        # (feature_sets) needs v14 or later. The current version itself is
        # pinned in the app's own tests (EngramConfigurationTests).
        self.assertGreaterEqual(description["format_version"], 14)
        (branch,) = description["architecture"]["engram"]["branches"]
        seed = branch["feature_sets"][0]["hash"].pop("seed")
        self.assertRegex(seed, r"^[0-9]+$", "a model file states its hash seed as a decimal string")
        self.assertEqual(branch, app_files.ENGRAM_BRANCH)

    def test_a_left_out_hash_seed_follows_the_init_seed_and_a_copied_branch_keeps_its_source_seed(self):
        """The rule itself (`childSeed(init seed, "engram/<name>/hash")`) is the
        app's (EngramSeedTests); this checks its observable consequences in the
        files the app writes. Fails if: the seed is drawn per process (two mints
        with init seed 1 disagree), ignores the init seed (seeds 1 and 3 agree),
        or a graft that copies the branch's tables re-derives the seed from its
        own init seed (the copied rows would then be read at other indices)."""
        paths = app_files.engram_files()

        def seed(name):
            (branch,) = dcm_arch.architecture(paths[name])["engram"]["branches"]
            return branch["feature_sets"][0]["hash"]["seed"]

        self.assertEqual(seed("minted"), seed("minted_again"))
        self.assertNotEqual(seed("minted"), seed("minted_other"))
        self.assertEqual(seed("regrafted"), seed("minted"))
        self.assertNotEqual(seed("grafted"), seed("minted"),
                            "a graft onto new tables derives the seed from its own init seed (2, not 1)")
        record = dcm_lineage.lineage_of(paths["regrafted"])
        (graft,) = record["derivation_history"][-1]["operations"]
        self.assertIn("engram0.table0.weight", graft["copied_tensors"])

    def test_the_layout_names_each_heads_bit_field_and_table(self):
        description = dcm_arch.describe(app_files.engram_files()["minted"])
        (layout,) = description["engram_layout"]
        self.assertEqual(layout["branch"], "engram0")
        self.assertEqual(layout["insertion"], "after_block 0")
        self.assertEqual(layout["trunk_channels"], TRUNK_CHANNELS)
        self.assertEqual(layout["hash_word_count"], 1)
        self.assertEqual(layout["hash_seed"], description["architecture"]["engram"]["branches"][0]["feature_sets"][0]["hash"]["seed"])
        self.assertEqual(layout["table_elements"], TABLE_ELEMENTS)
        # An fp32 model with model-dtype storage: 4 bytes per element in the graph and on disk.
        self.assertEqual(layout["table_data_type_in_graph"], "float32")
        self.assertEqual(layout["table_bytes_on_disk"], 4 * TABLE_ELEMENTS)
        self.assertEqual([(h["word"], h["bit_offset"], h["bit_count"], h["rows"], h["width"], h["tensor"])
                          for h in layout["heads"]],
                         [(0, 0, 8, 256, 4, "engram0.table0.weight"), (0, 8, 7, 128, 2, "engram0.table1.weight")])

    def test_the_weight_plan_and_parameter_count_include_the_branch(self):
        plain = dcm_arch.describe(app_files.base_file())
        description = dcm_arch.describe(app_files.engram_files()["minted"])
        branch_tensors = [(w["kind"], w["name"], w["shape"]) for w in description["weight_plan"]
                          if w["name"].startswith("engram0.")]
        self.assertEqual(branch_tensors, [
            ("embeddingTable", "engram0.table0.weight", [256, 4]),
            ("embeddingTable", "engram0.table1.weight", [128, 2]),
            ("conv", "engram0.value.weight", [TRUNK_CHANNELS, 6, 1, 1]),
            ("conv", "engram0.key.weight", [TRUNK_CHANNELS, 6, 1, 1])])
        self.assertEqual(description["parameter_count"],
                         plain["parameter_count"] + TABLE_ELEMENTS + PROJECTION_ELEMENTS)

    def test_the_architecture_readers_work_unchanged(self):
        """The ReZero and site-activation readers see the same trunk as the plain
        model's: the branch adds no block and changes no site."""
        paths = app_files.engram_files()
        for name in ("minted", "grafted"):
            with self.subTest(name):
                blocks = dcm_arch.rezero_blocks(paths[name])
                plain_blocks = dcm_arch.rezero_blocks(app_files.base_file())
                self.assertEqual([(b.use_rezero, b.alpha_cap) for b in blocks],
                                 [(b.use_rezero, b.alpha_cap) for b in plain_blocks])
                self.assertEqual(dcm_arch.site_activations(paths[name]),
                                 dcm_arch.site_activations(app_files.base_file()))

    def test_a_v13_file_from_the_build_before_v14_reads_as_one_feature_set(self):
        """Protects: a format-v13 Engram file an older build wrote (checked in,
        `app_files.V13_ENGRAM_FILE`) describes through this build as format 13
        with its branch in the current form, one feature set, and the hash seed
        and bit layout that build wrote. Fails if: the v13 branch form is
        refused, reshaped, or read with another seed or layout."""
        try:
            dcm_arch.app_binary()
        except dcm_arch.ArchitectureError as error:
            if "DCM_BINARY" in os.environ:
                raise
            self.skipTest(str(error))
        description = dcm_arch.describe(app_files.V13_ENGRAM_FILE)
        self.assertEqual(description["format_version"], 13)
        (branch,) = description["architecture"]["engram"]["branches"]
        (feature_set,) = branch["feature_sets"]
        self.assertEqual(feature_set["feature_set"], "patch3x3_square")
        self.assertEqual(feature_set["hash"]["seed"], app_files.V13_ENGRAM_HASH_SEED)
        (layout,) = description["engram_layout"]
        self.assertEqual(layout["hash_seed"], app_files.V13_ENGRAM_HASH_SEED)
        self.assertEqual([(h["word"], h["bit_offset"], h["bit_count"], h["rows"], h["width"], h["tensor"])
                          for h in layout["heads"]],
                         [(0, 0, 8, 256, 4, "engram0.table0.weight"), (0, 8, 7, 128, 2, "engram0.table1.weight")])

    def test_an_engram_branch_in_a_v12_header_is_refused(self):
        """A v12 build ignores the key and would build the plain network, so the app
        refuses the pairing; the reader surfaces that as an ArchitectureError."""
        paths = app_files.engram_files()
        header, data = app_files.read_file(paths["minted"])
        header["__metadata__"]["dcm_format_version"] = "12"
        path = os.path.join(os.path.dirname(paths["minted"]), "engram-at-v12.safetensors")
        app_files.write_file(path, header, data)
        try:
            with self.assertRaisesRegex(dcm_arch.ArchitectureError, r"'engram'.*needs format v13"):
                dcm_arch.describe(path)
        finally:
            os.remove(path)


class LineageTests(unittest.TestCase):
    """Protects: dcm_lineage reads the schema-8 records Engram files carry (the init
    seed with its source and the start facts), the graft's derivation history, and
    derives one run per file. Fails if: a schema-8 record or a graft's record is
    refused or misread, or a folder holding Engram files reports errors."""

    def test_the_minted_record_is_schema_8_with_its_init_seed_source(self):
        minted = app_files.engram_files()["minted"]
        record = dcm_lineage.lineage_of(minted)
        self.assertEqual(record["schema"], 8)
        self.assertEqual(record["invocation"]["path_kind"], "new_model")
        self.assertEqual(record["rng"]["init_seed"], "1")
        self.assertEqual(record["rng"]["init_seed_source"], {"recorded": True, "value": {"kind": "entered"}})
        # `--new-model` calibrates the running statistics on the warmup game, in
        # the architecture's precision (lineage schema 8 start facts).
        self.assertEqual(record["rng"]["init_running_statistics_start"],
                         {"recorded": True, "value": {"kind": "calibrated_warmup", "warmup_stream": "init.bn_calibration",
                                                      "warmup_plies": 64, "stream_derivation": "v1"}})
        self.assertEqual(record["rng"]["init_compute_data_type"],
                         {"recorded": True, "value": dcm_arch.describe(minted)["architecture"]["compute_data_type"]})
        self.assertEqual(record["derivation_history"], [])

    def test_the_grafted_record_names_the_new_branch_tensors(self):
        record = dcm_lineage.lineage_of(app_files.engram_files()["grafted"])
        self.assertEqual(record["schema"], 8)
        (graft,) = record["derivation_history"][-1]["operations"]
        self.assertEqual(graft["operation"], "graft")
        self.assertEqual(graft["init_seed"], "2")
        self.assertEqual(graft["per_tensor_init"], {"engram0.table0.weight": "engram_table_normal",
                                                    "engram0.table1.weight": "engram_table_normal",
                                                    "engram0.value.weight": "zero",
                                                    "engram0.key.weight": "he_normal"})
        self.assertNotIn("engram0.table0.weight", graft["copied_tensors"])
        self.assertIn("blocks.0.conv1.weight", graft["copied_tensors"])

    def test_a_folder_of_engram_files_derives_one_run_per_file(self):
        paths = app_files.engram_files()
        recorded, unrecorded, errors = dcm_lineage.scan_files([paths["minted"], paths["grafted"]])
        self.assertEqual((len(recorded), unrecorded, errors), (2, {}, {}))
        table = dcm_lineage.segment_table(dcm_lineage.derive_runs(recorded))
        self.assertEqual(sorted(run["path_kinds"][0] for run in table.values()), ["derive", "new_model"])
        json.dumps(table)

    def test_the_checkpoint_inventory_lists_every_file(self):
        folder = os.path.dirname(app_files.engram_files()["minted"])
        entries = ckpt_inventory.scan([folder], want_sha=False)
        self.assertEqual(sorted(os.path.basename(e["path"]) for e in entries),
                         ["grafted.safetensors", "minted.safetensors", "minted_again.safetensors",
                          "minted_other.safetensors", "regrafted.safetensors"])
        for entry in entries:
            with self.subTest(entry["path"]):
                self.assertNotIn("error", entry)
                self.assertEqual(entry["lineage"]["cum_trainer_step"], 0)


if __name__ == "__main__":
    unittest.main()
