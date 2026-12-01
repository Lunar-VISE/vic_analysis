from astropy.io import fits

from vic_analysis.stitching.world_grid import WorldGrid

wg = WorldGrid(
    "Filter4",
    "F:/panorama_testing/vic_pano2_100626_90degrees/stitched_panoramas_plane",
    overwrite=False,
)

pano = wg.panorama
pano_chunked = pano.chunk({"xdim": pano.sizes["xdim"], "zdim": 10})
pano_interpolated = pano_chunked.interpolate_na("xdim", max_gap=1)

print(pano.shape)
print(pano_interpolated.shape)

# hdu = fits.PrimaryHDU(pano_interpolated[::-1, :])
# hdu.writeto(
#     "F:/panorama_testing/vic_pano2_100626_90degrees/stitched_panoramas_plane/Filter4/Filter4_pano_interp.fits",
#     overwrite=True,
# )

# zcrd = np.asarray(pano.coords["zdim"])
# xcrd = np.asarray(pano.coords["xdim"])
# crd_arr_z, crd_arr_x = np.meshgrid(zcrd, xcrd)
# crd_arr = np.stack([crd_arr_z.ravel(), crd_arr_x.ravel()], axis=-1)
# interp = RegularGridInterpolator((zcrd, xcrd), pano.values, method="pchip")
# print(np.all(np.isfinite(crd_arr)))
# new_grid = interp(crd_arr)
# print(new_grid.shape)
