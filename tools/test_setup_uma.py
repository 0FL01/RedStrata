"""CPU-only AMD policy and unified-memory regression tests. No GPU or network."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup
GIB = 1 << 30

def fake_gpu(root: Path, node: int, ver: int, simd: int, minor: int, pci_id: int, vram: int, gtt: int,
             product: str | None = None, card: int | None = None) -> None:
    """One KFD GPU node + its drm device, laid out as the kernel does (see the module docstring)."""
    n = root / "class/kfd/kfd/topology/nodes" / str(node)
    n.mkdir(parents=True, exist_ok=True)
    (n / "properties").write_text(f"cpu_cores_count 0\nsimd_count {simd}\nmem_banks_count 1\n"
                                  f"gfx_target_version {ver}\nvendor_id 4098\ndevice_id {pci_id}\n"
                                  f"drm_render_minor {minor}\nlocal_mem_size 0\n")
    d = root / f"class/drm/renderD{minor}/device"
    d.mkdir(parents=True, exist_ok=True)
    for name, val in (("vendor", "0x1002"), ("device", f"0x{pci_id:04x}"), ("mem_info_vram_total", str(vram)),
                      ("mem_info_gtt_total", str(gtt))):
        (d / name).write_text(val + "\n")
    if product:
        (d / "product_name").write_text(product + "\n")
    if card is not None:                              # /sys/class/drm/card<N>/device (what amd_pci_devices reads)
        c = root / f"class/drm/card{card}/device"
        c.mkdir(parents=True, exist_ok=True)
        for name in ("vendor", "device", "mem_info_vram_total", "mem_info_gtt_total"):
            (c / name).write_text((d / name).read_text())


def cpu_node(root: Path, node: int = 0) -> None:
    n = root / "class/kfd/kfd/topology/nodes" / str(node)
    n.mkdir(parents=True, exist_ok=True)
    (n / "properties").write_text("cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\nvendor_id 0\ndevice_id 0\n")


class UmaPolicy(unittest.TestCase):
    def setUp(self):
        for name, value in (("WIN", False), ("GFX1103_OPT_IN", True)):
            patch = mock.patch.object(setup, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_exact_architecture_and_suffix(self):
        for arch in ("gfx1103", "gfx1103:sramecc-:xnack-"):
            self.assertTrue(setup.gfx_arch_is(arch, "gfx1103"))
            self.assertTrue(setup.is_uma_apu({"arch": arch}))
        for arch in ("gfx11030", "gfx110", "gfx1103-x", "gfx1151", "gfx1150", "gfx1201", "", None):
            self.assertFalse(setup.is_uma_apu({"arch": arch}))

    def test_opt_in_still_controls_the_setup_profile(self):
        with mock.patch.object(setup, "GFX1103_OPT_IN", False):
            self.assertFalse(setup.is_uma_apu({"arch": "gfx1103"}))

    def test_all_retained_rdna2_devices_are_admitted(self):
        for i in range(7):
            arch = f"gfx103{i}"
            self.assertIsNone(setup.amd_problem({"arch": arch}))
            self.assertIn(arch, setup.ROCM_INDEXES)

    def test_retired_devices_are_identifiable_but_rejected(self):
        for arch in ("gfx906", "gfx1010", "gfx1011", "gfx1012", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"):
            self.assertIsNotNone(setup.amd_problem({"arch": arch}))
            self.assertNotIn(arch, setup.ROCM_INDEXES)
        self.assertEqual(setup.win_amd_arch(0x1586, "Radeon 8060S"), "gfx1151")
        self.assertEqual(setup.win_amd_arch(0x7550, "RX 9070 XT"), "gfx1201")

    def test_shared_memory_is_not_counted_twice(self):
        g = setup.amd_apply_uma({"arch": "gfx1103", "vram_gb": 2.0}, 28.0, 30.0)
        self.assertEqual(g["shared_gb"], 24.0)   # 6 GiB left for the OS
        self.assertEqual(g["vram_gb"], 26.0)
        self.assertEqual(setup.low_ram_vram(g), 2.0)
        self.assertIn("shared", setup.amd_mem_text(g))
        before = dict(g)
        setup.amd_apply_uma(g, 28.0, 30.0)
        self.assertEqual(g, before)              # a second probe cannot add the pool again

    def test_small_ram_never_makes_a_negative_pool(self):
        g = setup.amd_apply_uma({"arch": "gfx1103", "vram_gb": 0.5}, 3.0, 4.0)
        self.assertEqual(g["shared_gb"], 0.0)
        self.assertEqual(g["vram_gb"], 0.5)

    def test_missing_gtt_uses_half_ram(self):
        g = setup.amd_apply_uma({"arch": "gfx1103", "vram_gb": 1.0}, 0, 30.0)
        self.assertEqual(g["shared_gb"], 15.0)

    def test_discrete_card_keeps_its_memory_and_wins_auto_selection(self):
        apu = setup.amd_apply_uma({"index": 0, "arch": "gfx1103", "vram_gb": 2.0}, 56.0, 62.0)
        dgpu = {"index": 1, "arch": "gfx1100", "vram_gb": 24.0}
        self.assertEqual(setup.amd_apply_uma(dict(dgpu), 56.0, 62.0), dgpu)
        self.assertIs(min([apu, dgpu], key=setup.amd_rank), dgpu)
        self.assertEqual(setup.low_ram_vram(dgpu), 24.0)

    def test_linux_topology_keeps_hip_numbers_and_memory(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "ram_gb", return_value=30.0):
            root = Path(d)
            cpu_node(root)
            fake_gpu(root, 1, 110003, 24, 128, 0x15BF, 2 * GIB, 24 * GIB, card=1)
            fake_gpu(root, 2, 110000, 192, 129, 0x744C, 24 * GIB, 0, card=2)
            cards = setup.amd_gpus(root)
            self.assertEqual([(g["index"], g["arch"]) for g in cards], [(0, "gfx1103"), (1, "gfx1100")])
            self.assertEqual(cards[0]["vram_gb"], 26.0)
            self.assertEqual(cards[1]["vram_gb"], 24.0)
            self.assertEqual(setup.amd_pci_devices(root)[0]["arch"], "gfx1103")

    def test_windows_uses_registry_carveout(self):
        adapters = [{"name": "AMD Radeon 780M", "pnp": r"PCI\VEN_1002&DEV_15BF", "ram": 2 * GIB}]
        registry = [{"DriverDesc": "AMD Radeon 780M", "MatchingDeviceId": r"PCI\VEN_1002&DEV_15BF",
                     "HardwareInformation.qwMemorySize": 2 * GIB}]
        with mock.patch.object(setup, "ram_gb", return_value=30.0):
            g = setup.amd_gpus_windows(adapters, registry)[0]
        self.assertEqual(g["dedicated_gb"], 2.0)
        self.assertEqual(g["shared_gb"], 15.0)
        self.assertEqual(g["vram_gb"], 17.0)

    def test_notes_are_only_for_supported_uma(self):
        g = setup.amd_apply_uma({"arch": "gfx1103", "vram_gb": 2.0}, 15.0, 30.0)
        text = "\n".join(setup.igpu_notes(g, 30.0))
        self.assertIn("gfx1103", text)
        self.assertIn("ttm.pages_limit", text)
        self.assertNotIn("Strix", text)
        self.assertEqual(setup.igpu_notes({"arch": "gfx1151"}, 128.0), [])

    def test_phoenix_switches_remain_setup_owned(self):
        self.assertTrue(setup.GFX1103_SWITCHES)
        self.assertLessEqual(set(setup.GFX1103_SWITCHES), setup.SETUP_ENV)


if __name__ == "__main__":
    unittest.main()
