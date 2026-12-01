#!/usr/bin/env python3
"""World-map view of the ORBCOMM SGP4 forecasts (reads existing Phase 1 outputs).

Panels: (A) predicted vs later-TLE reference ground track for one 24 h forecast,
(B) where on Earth each 24 h forecast lands and how large its error is, all five
satellites, (C) error growth along the A forecast, (D) ECDF of 24 h errors.

Frame handling: SGP4 gives TEME. For plotting only, TEME -> Earth-fixed uses the
GMST rotation with UT1 ~ UTC and no polar motion (sub-km, invisible at map scale).
Reference tracks are later-TLE SGP4 estimates, not measured truth.
Requires: global-land-mask (coastlines/land, bundled offline).
"""
import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from sgp4.api import Satrec, jday
from sgp4.propagation import gstime

A_WGS, F_WGS = 6378.137, 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)


def utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def teme_to_latlon(r_km, jd, fr):
    """TEME position (km) at UTC (jd, fr) -> geodetic lat, lon (deg), altitude (km)."""
    g = np.array([gstime(a + b) for a, b in zip(np.atleast_1d(jd), np.atleast_1d(fr))])
    x = np.cos(g) * r_km[:, 0] + np.sin(g) * r_km[:, 1]
    y = -np.sin(g) * r_km[:, 0] + np.cos(g) * r_km[:, 1]
    z = r_km[:, 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(6):
        n = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + E2 * n * np.sin(lat), p)
    n = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), alt


def track(sat, t0, hours, step_s=60):
    ts = np.arange(0, hours * 3600 + 1, step_s)
    jd0, fr0 = jday(t0.year, t0.month, t0.day, t0.hour, t0.minute, t0.second + t0.microsecond / 1e6)
    jd = np.full(len(ts), jd0)
    fr = fr0 + ts / 86400.0
    e, r, v = sat.sgp4_array(jd, fr)
    ok = e == 0
    lat, lon, _ = teme_to_latlon(r[ok], jd[ok], fr[ok])
    return ts[ok] / 3600, r[ok], lat, lon


def point(sat, t):
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute, t.second + t.microsecond / 1e6)
    e, r, v = sat.sgp4(jd, fr)
    if e:
        return None
    lat, lon, _ = teme_to_latlon(np.array([r]), [jd], [fr])
    return lat[0], lon[0]


def load_sats(norad, root):
    sats = {}
    with open(Path(root) / str(norad) / "tle_catalog.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sats[row["gp_id"]] = Satrec.twoline2rv(row["tle_line1"], row["tle_line2"])
    return sats


def load_cases(norad, results_root, horizon):
    with open(Path(results_root) / str(norad) / "phase1_corrected" / "sgp4_per_forecast.csv",
              newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if float(r["horizon_hours"]) == horizon]


def draw_base(ax, land):
    ax.imshow(land, extent=(-180, 180, -90, 90), origin="lower", cmap="Greys",
              vmin=0, vmax=1.6, aspect="auto", interpolation="nearest", zorder=0)
    ax.contour(np.linspace(-180, 180, land.shape[1]), np.linspace(-90, 90, land.shape[0]),
               land > 0, levels=[0.5], colors="0.25", linewidths=0.5, zorder=1)
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
    ax.set_xticks(range(-180, 181, 60)); ax.set_yticks(range(-90, 91, 30))
    ax.grid(color="k", alpha=0.12, lw=0.5)
    ax.set_xlabel("Longitude (deg)"); ax.set_ylabel("Latitude (deg)")


def plot_line(ax, lon, lat, **kw):
    lon = lon.copy(); lat = lat.copy().astype(float)
    jump = np.abs(np.diff(lon)) > 180          # break the line at the date line
    lat[1:][jump] = np.nan
    ax.plot(lon, lat, **kw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--norads", type=int, nargs="+", default=[41179, 41180, 41181, 41182, 41183])
    p.add_argument("--example", type=int, default=41181, help="satellite for the track panel")
    p.add_argument("--horizon-hours", type=float, default=24)
    p.add_argument("--catalog-root", default="data/orbcomm/processed")
    p.add_argument("--results-root", default="results/orbcomm")
    p.add_argument("--test-start", default="2025-10-07T00:00:00+00:00",
                   help="example case is the one closest to the median error after this date")
    p.add_argument("--output", default="results/orbcomm/figures/orbcomm_world_map.png")
    a = p.parse_args()

    from global_land_mask import globe
    lats, lons = np.linspace(-90, 90, 541), np.linspace(-180, 180, 1081)
    land = globe.is_land(lats[:, None], lons[None, :]).astype(float) * 0.45   # light grey land

    # ---- panel A/C: one example forecast (closest to the median error: not cherry-picked)
    sats = load_sats(a.example, a.catalog_root)
    cases = [c for c in load_cases(a.example, a.results_root, a.horizon_hours)
             if utc(c["origin_utc"]) >= utc(a.test_start)]
    errs = np.array([float(c["position_error_m"]) for c in cases]) / 1000
    case = cases[int(np.argmin(np.abs(errs - np.median(errs))))]
    origin, target = utc(case["origin_utc"]), utc(case["target_utc"])
    src, ref = sats[case["source_gp_id"]], sats[case["reference_gp_id"]]
    th, r_f, lat_f, lon_f = track(src, origin, a.horizon_hours)
    _, r_r, lat_r, lon_r = track(ref, origin, a.horizon_hours)
    n = min(len(r_f), len(r_r))
    err_t = np.linalg.norm(r_f[:n] - r_r[:n], axis=1)

    # ---- panel B/D: target points of every forecast, all satellites
    pts = []
    for norad in a.norads:
        s = load_sats(norad, a.catalog_root)
        for c in load_cases(norad, a.results_root, a.horizon_hours):
            pt = point(s[c["source_gp_id"]], utc(c["target_utc"]))
            if pt:
                pts.append((norad, pt[0], pt[1], float(c["position_error_m"]) / 1000))
    pts = np.array(pts)

    fig = plt.figure(figsize=(13, 13.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[3, 3, 1.7], hspace=0.38, wspace=0.22)

    axA = fig.add_subplot(gs[0, :]); draw_base(axA, land)
    plot_line(axA, lon_r, lat_r, color="tab:orange", lw=3.2, alpha=0.8, label="reference (later TLE, SGP4)")
    plot_line(axA, lon_f, lat_f, color="tab:blue", lw=1.0, label="forecast (source TLE, SGP4)")
    axA.plot(lon_f[0], lat_f[0], "o", color="green", ms=9, zorder=5, label="forecast origin")
    axA.plot(lon_f[n - 1], lat_f[n - 1], "*", color="red", ms=15, zorder=5,
             label=f"target, +{a.horizon_hours:g} h")
    axA.set_title(f"A. ORBCOMM {a.example}: {a.horizon_hours:g} h forecast from {origin:%Y-%m-%d %H:%M} UTC "
                  f"(error at target {np.linalg.norm(r_f[n-1]-r_r[n-1]):.2f} km; tracks overlap at map scale)")
    axA.legend(loc="lower left", fontsize=8, framealpha=0.9)

    axB = fig.add_subplot(gs[1, :]); draw_base(axB, land)
    order = np.argsort(pts[:, 3])
    markers = dict(zip(a.norads, "osD^v"))
    for norad in a.norads:
        m = pts[:, 0] == norad
        o = np.argsort(pts[m, 3])
        sc = axB.scatter(pts[m, 2][o], pts[m, 1][o], c=pts[m, 3][o], s=22, alpha=0.9, marker=markers[norad],
                         cmap="plasma", norm=LogNorm(0.05, 100), edgecolors="k", linewidths=0.25,
                         zorder=3, label=str(norad))
    cb = fig.colorbar(sc, ax=axB, pad=0.01, fraction=0.025); cb.set_label("24 h SGP4 position error (km, log scale)")
    axB.set_title(f"B. Where the {a.horizon_hours:g} h forecasts land (sub-satellite point at target time) and their error, "
                  f"{len(pts)} forecasts, 5 satellites")
    axB.legend(title="NORAD", loc="lower left", fontsize=8, ncol=5, framealpha=0.9)

    axC = fig.add_subplot(gs[2, 0])
    axC.plot(th[:n], err_t, color="tab:blue")
    axC.set_title("C. Forecast-to-reference distance over the 24 h of case A")
    axC.set_xlabel("Hours after origin"); axC.set_ylabel("km"); axC.grid(alpha=0.3)

    axD = fig.add_subplot(gs[2, 1])
    for norad in a.norads:
        e = np.sort(pts[pts[:, 0] == norad, 3])
        axD.step(e, np.arange(1, len(e) + 1) / len(e), where="post", label=str(norad))
    axD.set_xscale("log"); axD.set_xlabel(f"{a.horizon_hours:g} h position error (km)"); axD.set_ylabel("fraction of forecasts")
    axD.set_title(f"D. ECDF of {a.horizon_hours:g} h forecast errors by satellite"); axD.grid(alpha=0.3, which="both")
    axD.legend(fontsize=8, title="NORAD")

    fig.suptitle("ORBCOMM SGP4 forecasts around the world (TEME to Earth-fixed via GMST; references are later-TLE estimates, not measured truth)",
                 fontsize=11, y=0.93)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("Saved", out, "| example case:", case["origin_utc"], "error %.2f km" % (np.linalg.norm(r_f[n-1]-r_r[n-1])),
          "| median of test-period cases: %.2f km" % np.median(errs), "| points:", len(pts))


if __name__ == "__main__":
    main()
