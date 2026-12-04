#!/usr/bin/env python3
"""SPHERA — planet-independent DEM-to-sphere deformation viewer.

Example:
  python3 sphera.py --data sphera_sample_earth.tif --radius 6371 \
      --radius-units km --elevation-units m --samples 300
"""
from __future__ import annotations

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.transform import from_bounds

UNIT_TO_METERS = {
    'm': 1., 'meter': 1., 'meters': 1.,
    'km': 1000., 'kilometer': 1000., 'kilometers': 1000.,
    'ft': .3048, 'foot': .3048, 'feet': .3048,
    'mi': 1609.344, 'mile': 1609.344, 'miles': 1609.344,
}


def parse_args():
    p = argparse.ArgumentParser(description='Display DEM elevations as a radially deformed sphere patch.')
    p.add_argument('--data', required=True, help='GeoTIFF/DEM file path')
    p.add_argument('--radius', required=True, type=float)
    p.add_argument('--radius-units', required=True, choices=sorted(UNIT_TO_METERS))
    p.add_argument('--elevation-units', required=True, choices=sorted(UNIT_TO_METERS))
    p.add_argument('--samples', type=int, default=300)
    p.add_argument('--vertical-exaggeration', type=float, default=1.)
    p.add_argument("--no-show", action="store_true", help="Compute diagnostics without opening a window")
    return p.parse_args()


def read_dem_bounds(path):
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError('The raster has no coordinate reference system (CRS).')
        bounds = transform_bounds(src.crs, 'EPSG:4326', *src.bounds, densify_pts=21)
        if not all(np.isfinite(bounds)) or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise ValueError('Invalid geographic bounds.')
        return bounds


def resample_dem(path, samples, bounds):
    west, south, east, north = bounds
    # Sample pixel centers, avoiding the exact boundary (which may be outside the raster).
    latitudes = np.linspace(north, south, samples, endpoint=False) - (north-south)/(2*samples)
    longitudes = np.linspace(west, east, samples, endpoint=False) + (east-west)/(2*samples)
    values = np.full((samples, samples), np.nan, dtype=np.float64)
    # GDAL performs reprojection and nearest-neighbor sampling in native code,
    # without allocating the entire source raster in Python.
    with rasterio.open(path) as src:
        reproject(source=rasterio.band(src, 1), destination=values,
                  src_nodata=src.nodata, dst_nodata=np.nan,
                  dst_transform=from_bounds(*bounds, samples, samples),
                  dst_crs='EPSG:4326', resampling=Resampling.nearest,
                  num_threads=2, warp_mem_limit=64)
    return latitudes, longitudes, values


def deform_sphere(latitudes, longitudes, elevation, radius_m, elevation_unit_to_m, vertical_exaggeration):
    radial_distance = radius_m + elevation * elevation_unit_to_m * vertical_exaggeration
    if np.any(np.isfinite(radial_distance) & (radial_distance <= 0)):
        raise ValueError("Deformation produces a nonpositive radial distance.")
    lon = np.deg2rad(longitudes)[None, :]
    lat = np.deg2rad(latitudes)[:, None]
    x = radial_distance * np.cos(lat) * np.cos(lon)
    y = radial_distance * np.cos(lat) * np.sin(lon)
    z = radial_distance * np.sin(lat)
    return x, y, z


class GlobeViewer:
    """Mouse-rotatable Matplotlib 3D surface, framed to the supplied data extent."""
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
        self.fig = plt.figure(figsize=(9, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_title('Planetary terrain — centered local view (meters)')
        self._draw_surface()

    def _draw_surface(self):
        valid = np.isfinite(self.x) & np.isfinite(self.y) & np.isfinite(self.z)
        if np.count_nonzero(valid) < 4:
            raise ValueError('Not enough valid terrain points to display.')
        # Translate only the plotted coordinates to improve numerical stability.
        origin = np.array([np.nanmean(a[valid]) for a in (self.x, self.y, self.z)])
        px, py, pz = (a - offset for a, offset in zip((self.x, self.y, self.z), origin))
        print('Render origin (m):', origin)
        self.ax.plot_surface(px, py, pz, cmap='terrain',
                             linewidth=0, antialiased=False, rcount=self.x.shape[0],
                             ccount=self.x.shape[1])
        # Frame the actual patch rather than an entire planet. Keep axis proportions
        # based on physical XYZ distances; don't stretch each axis equally.
        lows = np.array([np.nanmin(a[valid]) for a in (px, py, pz)])
        highs = np.array([np.nanmax(a[valid]) for a in (px, py, pz)])
        spans = highs - lows
        longest = max(float(np.max(spans)), 1.0)
        spans = np.maximum(spans, longest * 0.01)
        centers = (lows + highs) / 2
        for setter, center, span in zip((self.ax.set_xlim, self.ax.set_ylim, self.ax.set_zlim), centers, spans):
            setter(center - span * .53, center + span * .53)
        self.ax.set_box_aspect(spans)
        self.ax.view_init(elev=25, azim=-60)
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')

    def show(self):
        plt.show()


def main():
    args = parse_args()
    if not np.isfinite(args.radius) or args.radius <= 0:
        raise ValueError('Radius must be a positive finite number.')
    if not 8 <= args.samples <= 1500:
        raise ValueError('Samples must be between 8 and 1500.')
    if not np.isfinite(args.vertical_exaggeration) or args.vertical_exaggeration <= 0:
        raise ValueError('Vertical exaggeration must be a positive finite number.')
    bounds = read_dem_bounds(args.data)
    print('Planetary Surface Viewer')
    print('------------------------')
    print('Geographic extent:', bounds)
    latitudes, longitudes, elevation = resample_dem(args.data, args.samples, bounds)
    valid = elevation[np.isfinite(elevation)]
    if not valid.size:
        raise ValueError('No valid elevation values found.')
    print(f'Valid samples: {valid.size:,}/{elevation.size:,}')
    print(f'Elevation range: {valid.min():g} to {valid.max():g} {args.elevation_units}')
    xyz = deform_sphere(latitudes, longitudes, elevation,
                        args.radius * UNIT_TO_METERS[args.radius_units],
                        UNIT_TO_METERS[args.elevation_units], args.vertical_exaggeration)
    print('\n--- GEOMETRY DIAGNOSTICS ---')
    for name, array in zip(('X', 'Y', 'Z'), xyz):
        finite = array[np.isfinite(array)]
        print(f'{name}: shape={array.shape}, finite={finite.size}/{array.size}')
        if finite.size:
            print(f'  min={finite.min():.6f}, max={finite.max():.6f}, span={np.ptp(finite):.6f} m')
    print('All coordinates finite:', all(np.isfinite(a).all() for a in xyz))
    print('----------------------------\n')
    print('Opening locally framed 3D viewer...')
    if not args.no_show:
        GlobeViewer(*xyz).show()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, rasterio.errors.RasterioIOError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        raise SystemExit(1)
