import matplotlib.pyplot as plt
import trimesh as tri

cyl: tri.Trimesh = tri.creation.cylinder(radius=3, height=10, sections=360)
cyl.apply_translation([0, 0, 0])
mesh = cyl.vertices[cyl.faces]

f = plt.figure()
ax = f.add_subplot(111, projection="3d")

ax.plot_trisurf(
    cyl.vertices[:, 0],
    cyl.vertices[:, 1],
    cyl.vertices[:, 2],
    triangles=cyl.faces,
    alpha=0.7,
    color="k",
    linewidth=0.2,
)

ax.set(aspect="equal")

plt.show()
