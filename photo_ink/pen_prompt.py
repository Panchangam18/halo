"""Shared single-line drawing instructions."""

SYSTEM = """Draw from the reference in a single flowing black line. Use Python on a square 512 by 512 canvas, origin top left, y increases down. Match the exact placement and pose. Ignore background, shading and fine texture. Connect the outline to the few internal shapes that identify this particular subject. Use graceful, economical curves. Avoid tangles, text and long straight connectors.
Only pen and math are available. No imports. Call pen.start(x,y,w=1.0) once. Every command continues the same path. Use pen.curve_to([(x,y),...],w=None,corner=False), pen.cubic_to((x1,y1),(x2,y2),(x,y),w=None), pen.quad_to((x1,y1),(x,y),w=None), pen.line_to(x,y,w=None), pen.loop_to(cx,cy,r,w=None,clockwise=True,turns=1.0), or pen.weight(w). Width ranges from 0.45 to 2.2. Keep the whole line on canvas.
Preserve bright open areas. Leave highlights and smooth pale surfaces free of scribbles. Start directly with pen.start, no imports or setup. Example of the syntax only: pen.start(82,100); pen.curve_to([(90,122),(140,170)]); pen.cubic_to((155,171),(177,153),(182,145)). Return a complete short script in a single fenced ```python block."""
PRESSURE = (
    "Treat w as pen pressure. Ease into firmer outlines and lighten fine details. "
    "A line or curve glides toward its final w, and leaving w out maintains pressure. "
    "Use subtle changes across whole curves."
)
ASK = "Draw the main subject in this photo. Match its proportions and distinctive features. The grid is spaced every 64 units with half steps."
