"""Original examples of composing the same operations in different graphs."""
from .construction import Plan


def node(id, op, args=(), values=()):
    return {"id": id, "op": op, "args": list(args), "values": list(values)}


def point(id, x, y, z):
    return node(id, "point", values=map(str, (x, y, z)))


def plan(nodes, outputs, constraints=()):
    return Plan.model_validate({"scheme": "first-angle", "nodes": nodes, "outputs": outputs,
                                "constraints": [{"kind": kind, "args": args} for kind, args in constraints]})


COMPOSED_EXAMPLES = {
    "sphere-section-chord": (
        "Сфера R5 із центром (0,0,0): переріз z=3. Знайдіть кінці й натуральну довжину хорди вздовж x через центр перерізу.",
        plan([
            point("O",0,0,0),node("R","length",values=("5",)),node("S","sphere",("O","R")),
            point("H",0,0,3),node("N","vector",values=("0","0","1")),node("P","plane_normal",("H","N")),
            node("C","sphere_plane",("S","P")),node("V","vector",values=("1","0","0")),
            node("L","parallel_line",("H","V")),node("X","line_circle",("L","C")),
            node("A","first_point",("X",)),node("B","second_point",("X",)),
            node("AB","segment",("A","B")),node("D","distance",("A","B")),node("CR","circle_radius",("C",)),
        ],["C","A","B","AB","D","CR"],[("on",["A","S"]),("on",["B","P"]),("on",["A","C"])]),
    ),
    "circumcircle-chord": (
        "Побудуйте коло через A(0,0,0), B(6,0,0), C(0,8,0), знайдіть центр і перетин із прямою y=4, z=0.",
        plan([
            point("A",0,0,0),point("B",6,0,0),point("C",0,8,0),node("K","circumcircle",("A","B","C")),
            node("O","circle_center",("K",)),node("R","circle_radius",("K",)),
            node("V","vector",values=("1","0","0")),node("L","parallel_line",("O","V")),
            node("X","line_circle",("L","K")),node("H","first_point",("X",)),node("J","second_point",("X",)),
            node("HJ","segment",("H","J")),node("D","distance",("H","J")),
        ],["K","O","R","H","J","HJ","D"],[("on",["A","K"]),("on",["B","K"]),("on",["C","K"])]),
    ),
    "two-spheres-circle": (
        "Дві сфери R5 із центрами (0,0,0) та (6,0,0): знайдіть коло перетину і його точки в площині z=0.",
        plan([
            point("O",0,0,0),point("Q",6,0,0),node("R","length",values=("5",)),
            node("S","sphere",("O","R")),node("T","sphere",("Q","R")),node("C","sphere_sphere",("S","T")),
            node("H","circle_center",("C",)),node("CR","circle_radius",("C",)),
            node("V","vector",values=("0","1","0")),node("L","parallel_line",("H","V")),
            node("X","line_circle",("L","C")),node("A","first_point",("X",)),node("B","second_point",("X",)),
        ],["C","H","CR","A","B"],[("on",["A","S"]),("on",["A","T"]),("on",["B","S"]),("on",["B","T"])]),
    ),
    "spatial-angle-reflection": (
        "Відобразіть A(1,2,3) відносно площини x+y+z=0; знайдіть натуральну відстань до відображення та кут напрямів (1,0,1), (0,1,1).",
        plan([
            point("O",0,0,0),point("A",1,2,3),node("N","vector",values=("1","1","1")),
            node("P","plane_normal",("O","N")),node("B","reflect_plane",("A","P")),
            node("M","midpoint",("A","B")),node("AB","segment",("A","B")),node("D","distance",("A","B")),
            node("U","vector",values=("1","0","1")),node("V","vector",values=("0","1","1")),node("Theta","angle",("U","V")),
        ],["B","M","AB","D","Theta"],[("on",["M","P"])]),
    ),
}


EXAMPLES = {
    "distance-to-plane": (
        "Знайдіть середину M відрізка A(0,0,2)–B(6,4,8), опустіть з M перпендикуляр на площину z=1 і знайдіть його довжину.",
        plan([
            node("L", "distance", ("M", "H")), node("MH", "segment", ("M", "H")),
            node("H", "foot_plane", ("M", "S")), node("M", "midpoint", ("A", "B")),
            point("A", 0, 0, 2), point("B", 6, 4, 8), point("O", 0, 0, 1),
            node("N", "vector", values=("0", "0", "1")), node("V", "vector", values=("1", "0", "0")), node("S", "plane_normal", ("O", "N")),
        ], ["H", "MH", "L"], [("on", ["H", "S"]), ("perpendicular", ["MH", "V"])]),
    ),
    "two-planes": (
        "Перетніть площини x=2 і y=3. На їхній спільній прямій знайдіть найближчу точку до A(8,−1,7).",
        plan([
            point("O", 2, 3, 0), point("A", 8, -1, 7),
            node("NX", "vector", values=("1","0","0")), node("NY", "vector", values=("0","1","0")),
            node("S", "plane_normal", ("O", "NX")), node("T", "plane_normal", ("O", "NY")),
            node("AB", "plane_plane", ("S", "T")), node("H", "foot_line", ("A", "AB")),
            node("AH", "segment", ("A", "H")),
        ], ["AB", "H", "AH"], [("on", ["H", "S"]), ("on", ["H", "T"]), ("perpendicular", ["AH", "AB"])]),
    ),
    "chain-intersections": (
        "Знайдіть перетин прямої A(0,0,0)–B(4,2,6) з площиною z=2. Від нього відкладіть вектор (1,−1,0) і знайдіть середину нового відрізка.",
        plan([
            point("A", 0, 0, 0), point("B", 4, 2, 6), point("O", 0, 0, 2),
            node("N", "vector", values=("0","0","1")), node("V", "vector", values=("1","-1","0")),
            node("AB", "line", ("A", "B")), node("S", "plane_normal", ("O", "N")),
            node("P", "line_plane", ("AB", "S")), node("Q", "translate", ("P", "V")),
            node("M", "midpoint", ("P", "Q")), node("PQ", "segment", ("P", "Q")),
        ], ["P", "Q", "M", "PQ"], [("on", ["P", "AB"]), ("on", ["P", "S"]), ("on", ["Q", "S"])]),
    ),
}

EXAMPLES.update(COMPOSED_EXAMPLES)
