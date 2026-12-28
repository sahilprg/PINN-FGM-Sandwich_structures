import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as cfg


def test_modelC_baseline_integrals():
    layers = cfg.build_modelC_layers(h=0.005, cf=0.60, n=2.0, n_core=20, homogenization="voigt")
    sec = cfg.compute_layered_section(layers, nu=0.30)
    assert math.isclose(sec["z0"] * 1e3, 0.8784, abs_tol=1e-3), f"z0={sec['z0']*1e3}"
    assert math.isclose(sec["D"], 2498.10, abs_tol=0.1), f"D={sec['D']}"
    assert math.isclose(sec["D_eff"], 1675.73, abs_tol=0.1), f"D_eff={sec['D_eff']}"
    assert math.isclose(sec["D_ratio"], 1.4908, abs_tol=1e-3), f"D/D_eff={sec['D_ratio']}"
    assert math.isclose(sec["m_bar"], 15.7203, abs_tol=1e-3), f"m_bar={sec['m_bar']}"

    area_net = 0.100 * 0.100 - math.pi * (0.010 ** 2)
    mass_g = sec["m_bar"] * area_net * 1000.0
    p0_500N = 500.0 / area_net
    ratio_tb = (cfg.MATERIAL_LIMITS["Al2O3_E_Pa"] * (0.0025 - sec["z0"])) / (
        cfg.MATERIAL_LIMITS["Al_E_Pa"] * (0.0025 + sec["z0"])
    )
    assert math.isclose(mass_g, 152.26, abs_tol=0.05), f"mass={mass_g}"
    assert math.isclose(p0_500N, 51621.74, abs_tol=0.1), f"p0={p0_500N}"
    assert math.isclose(ratio_tb, 2.6056, abs_tol=1e-3), f"ratio={ratio_tb}"


def test_homogeneous_isotropic_exact_limits():
    E, nu, rho, h = 70e9, 0.30, 2707.0, 0.005
    G = E / (2.0 * (1.0 + nu))
    layers = [(-0.5 * h, 0.5 * h, E, rho)]
    sec = cfg.compute_layered_section(layers, nu=nu)
    D_exact = E * (h ** 3) / (12.0 * (1.0 - nu ** 2))
    S_56 = (5.0 / 6.0) * G * h
    assert abs(sec["z0"]) < 1e-15
    assert abs(sec["B"]) < 1e-12
    assert math.isclose(sec["D_eff"], D_exact, rel_tol=1e-12)
    assert math.isclose(sec["S_exact"], S_56, rel_tol=1e-12), f"S_exact={sec['S_exact']} vs 5/6Gh={S_56}"


def test_symmetric_sandwich_zero_coupling():
    layers = [(-0.0025, -0.0015, 70e9, 2707.0), (-0.0015, 0.0015, 1e9, 920.0), (0.0015, 0.0025, 70e9, 2707.0)]
    sec = cfg.compute_layered_section(layers, nu=0.30)
    assert abs(sec["B"]) < 1e-9
    assert abs(sec["z0"]) < 1e-12
    assert math.isclose(sec["D"], sec["D_eff"], rel_tol=1e-12)
    # Soft core equilibrium shear stiffness must be MUCH smaller than Voigt 5/6 G_avg h
    assert sec["S_exact"] < 0.25 * sec["S_voigt"], "Soft core S_exact should be far below Voigt!"


def test_mori_tanaka_bounds_and_effect():
    E_Al, E_Cer = 70e9, 380e9
    assert math.isclose(cfg.mori_tanaka_modulus(E_Al, E_Cer, 0.0), E_Al, rel_tol=1e-12)
    assert math.isclose(cfg.mori_tanaka_modulus(E_Al, E_Cer, 1.0), E_Cer, rel_tol=1e-12)
    E_mt_50 = cfg.mori_tanaka_modulus(E_Al, E_Cer, 0.5)
    E_voigt_50 = 0.5 * (E_Al + E_Cer)
    assert E_Al < E_mt_50 < E_voigt_50, f"Mori-Tanaka {E_mt_50/1e9:.1f} must sit below Voigt {E_voigt_50/1e9:.1f}"

    sec_v = cfg.compute_layered_section(cfg.build_modelC_layers(homogenization="voigt"))
    sec_mt = cfg.compute_layered_section(cfg.build_modelC_layers(homogenization="mori_tanaka"))
    df_pct = (math.sqrt(sec_mt["D_eff"] / sec_v["D_eff"]) - 1.0) * 100.0
    print(f"  [Info] Model C baseline Mori-Tanaka vs Voigt: D_eff={sec_mt['D_eff']:.2f} vs {sec_v['D_eff']:.2f} N.m (f1 shift {df_pct:+.2f}%)")


def test_navier_ssss_frequency_prior():
    layers = cfg.build_modelC_layers(h=0.005, cf=0.60, n=2.0)
    sec = cfg.compute_layered_section(layers, nu=0.30)
    a = 0.100
    lam = 2.0 * ((math.pi / a) ** 2)
    f1_ssss_m = (1.0 / (2.0 * math.pi)) * math.sqrt(
        (sec["D_eff"] * (lam ** 2) / (1.0 + sec["D_eff"] * lam / sec["S_exact"])) / (sec["m_bar"] + sec["I2"] * lam)
    )
    f1_ssss_i = (1.0 / (2.0 * math.pi)) * math.sqrt(
        (sec["D"] * (lam ** 2) / (1.0 + sec["D"] * lam / sec["S_exact"])) / (sec["m_bar"] + sec["I2"] * lam)
    )
    assert 3150.0 < f1_ssss_m < 3280.0, f"Intact SSSS-M f1={f1_ssss_m}"
    assert 3700.0 < f1_ssss_i < 3950.0, f"Intact SSSS-I f1={f1_ssss_i}"
    print(f"  [Info] Intact analytical Model C: SSSS-M={f1_ssss_m:.2f} Hz | SSSS-I={f1_ssss_i:.2f} Hz (+{(f1_ssss_i/f1_ssss_m-1)*100:.1f}%)")


if __name__ == "__main__":
    tests = [
        test_modelC_baseline_integrals,
        test_homogeneous_isotropic_exact_limits,
        test_symmetric_sandwich_zero_coupling,
        test_mori_tanaka_bounds_and_effect,
        test_navier_ssss_frequency_prior,
    ]
    for fn in tests:
        fn()
        print(f"  [PASS] {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} physics unit tests PASSED.")
