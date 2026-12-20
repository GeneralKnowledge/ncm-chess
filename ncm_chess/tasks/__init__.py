"""Task families T1-T6."""
from . import composite, endgames, geometry, king, pawns, tactics

FAMILIES = {f.name: f for f in (
    geometry.FAMILY, tactics.FAMILY, pawns.FAMILY, king.FAMILY, endgames.FAMILY, composite.FAMILY,
)}
