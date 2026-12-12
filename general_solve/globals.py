# globals.py

def init():
    global LAG,DEBUG,CENTERED
    LAG = False
    DEBUG = False
    # even-degree splines centred on their dofs (knots at the midpoints
    # between dofs). For side data with even p normal to the face and odd p
    # along it this puts every knot at a cell centre, so the component is
    # built on the cell geometry (see variable.geometric_dofloc)
    CENTERED = True
