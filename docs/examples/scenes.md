---
description: Eight examples that write an interactive 3D page - a mesh, a robot, a batch of environments, cloth, a soft body, ropes, particles, and a comparison.
order: 11
---

# Pages to turn around

Each script ends with `write_html`, which makes one file with the 3D viewer
inside. The viewers on this page show the same recordings.

(mesh)=
## A shape colored by a value

`mesh.py` is the [first scene](../start/index.md#the-first-scene) of the docs. It
writes a page and a picture from one scene.

(robot)=
## Rigid bodies

Bodies that only move and turn are the cheapest thing to show: their geometry is
stored once, then 7 numbers per body and frame. This recording is 40 KB. For a real
robot, load one mesh per link with `rillfacet.assets.load_mesh`.

```{clip} robot
:alt: A two-link robot arm moves its red tool along a blue curve in the air. A label shows the tool's speed.
```

```{literalinclude} ../../python/rillfacet/examples/robot.py
:language: python
```

(envs)=
## Many copies side by side

`instances` draws one system many times, each with its own poses, colors and
labels, as in a batch of reinforcement learning environments.

```{clip} envs
:alt: 25 cart-poles on a grid, each with the angle of its pole. The front row falls over and turns red, the others balance.
```

```{literalinclude} ../../python/rillfacet/examples/envs.py
:language: python
```

(cloth)=
## Cloth

When everything moves, every vertex is stored. Recordings keep 25 samples a second
and the viewer interpolates between them, so this one takes 510 KB for 4 seconds.

```{clip} cloth
:alt: A square cloth falls onto a ball and drapes over it, colored by its speed.
```

```{literalinclude} ../../python/rillfacet/examples/cloth.py
:language: python
```

(soft-body)=
## A soft body

`soft_body` takes the whole tetrahedral mesh, with a value per vertex or per
tetrahedron, and keeps its surface.

```{clip} soft_body
:alt: A square beam twists to and fro while it sways. Its middle glows yellow where the strain is largest.
```

```{literalinclude} ../../python/rillfacet/examples/soft_body.py
:language: python
```

(ropes)=
## Ropes

`curves` draws tubes along edges, colored per node or, as here, per edge. Several
ropes can share one object.

```{clip} ropes
:alt: Twelve ropes of growing length hang from a bar and swing. They start together and drift out of step, brightest where the tension is high.
```

```{literalinclude} ../../python/rillfacet/examples/ropes.py
:language: python
```

(particles)=
## Particles

Positions of `points` are stored exactly, without interpolation, so they cost more
than the vertices of a cloth: 1.2 MB here. The number of points must stay the same
during a recording; points at NaN are not drawn.

```{clip} particles
:alt: 600 particles stream along the two wings of the Lorenz attractor, red where they are fast.
```

```{literalinclude} ../../python/rillfacet/examples/particles.py
:language: python
```

(compare)=
## Expected against actual

The most useful picture when something is off: the reference, see-through, over the
result, with the error drawn in.

```{clip} compare
:alt: A solid orange brick and a see-through green one fly along two parabolas that drift apart. A red line and a label show the distance between them.
```

```{literalinclude} ../../python/rillfacet/examples/compare.py
:language: python
```
