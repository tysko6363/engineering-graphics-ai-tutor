"""Reference coordinates and independent implicit-equation checks for composed graphs."""
import unittest
from sympy import ImmutableMatrix as V, Rational, simplify, sqrt

from app import exact_curves as g
from app.construction import ConstructionError, run
from app.construction_examples import EXAMPLES, node, plan, point


class ExactCurveTests(unittest.TestCase):
    def test_composed_reference_problems(self):
        references = {
            "sphere-section-chord": {"A":["-4","0","3"],"B":["4","0","3"],"D":"8","CR":"4"},
            "circumcircle-chord": {"O":["3","4","0"],"R":"5","D":"10"},
            "two-spheres-circle": {"H":["3","0","0"],"CR":"4","A":["3","-4","0"]},
            "spatial-angle-reflection": {"B":["-3","-2","-1"],"D":"4*sqrt(3)","Theta":"60"},
        }
        for key, expected in references.items():
            with self.subTest(key=key):
                result=run(EXAMPLES[key][1])
                for name,value in expected.items():
                    self.assertEqual(result["outputs"][name]["exact"],value)
                seen=set()
                for frame in result["scene"]["steps"]:
                    self.assertTrue(set(frame["operation"]["depends_on"])<=seen)
                    seen.add(frame["operation"]["id"])

    def test_arbitrary_plane_sphere_circle_equations(self):
        center=V([2,-3,4]); n=V([1,2,2]); p=center+n/3
        c,normal,r=g.sphere_plane((center,Rational(5)),(p,n))
        self.assertEqual(c,p)
        self.assertEqual(r,2*sqrt(6))
        u=V([2,-1,0])/sqrt(5); v=n.cross(u)/3
        for a,b in [(1,0),(0,1),(Rational(3,5),Rational(4,5))]:
            hit=c+r*(a*u+b*v)
            self.assertEqual(simplify(n.dot(hit-p)),0)
            self.assertEqual(simplify((hit-center).dot(hit-center)),25)
        self.assertTrue(g.verify("sphere_plane",[(center,Rational(5)),(p,n)],(c,n,r)))
        self.assertFalse(g.verify("sphere_plane",[(center,Rational(5)),(p,n)],(c,n,r+1)))

    def test_circle_intersections_coplanar_and_spatial(self):
        circle=(V([0,0,0]),V([0,0,1]),Rational(5))
        other=(V([6,0,0]),V([0,0,-2]),Rational(5))
        self.assertEqual(set(g.circle_circle(circle,other)),{V([3,4,0]),V([3,-4,0])})
        tilted=(V([0,0,0]),V([1,0,0]),Rational(5))
        self.assertEqual(set(g.circle_circle(circle,tilted)),{V([0,5,0]),V([0,-5,0])})
        for ring in [other,tilted]:
            for p in g.circle_circle(circle,ring):
                for c,n,r in (circle,ring):
                    self.assertEqual(n.dot(p-c),0)
                    self.assertEqual((p-c).dot(p-c),r*r)
        self.assertEqual(g.circle_circle(circle,(V([0,0,1]),circle[1],circle[2])),())
        self.assertEqual(g.circle_circle(circle,(V([10,0,0]),circle[1],circle[2])),(V([5,0,0]),))
        with self.assertRaisesRegex(ValueError,"збігаються"):
            g.circle_circle(circle,circle)

    def test_empty_tangent_and_line_plane_incidence(self):
        ball=(V([0,0,0]),Rational(5)); axis=V([1,0,0])
        self.assertEqual(g.line_sphere((V([0,0,6]),axis),ball),())
        self.assertEqual(g.line_sphere((V([0,0,5]),axis),ball),(V([0,0,5]),))
        circle=(ball[0],V([0,0,1]),ball[1])
        self.assertEqual(g.line_circle((V([5,0,-1]),V([0,0,1])),circle),(V([5,0,0]),))
        self.assertEqual(g.line_circle((V([0,0,-1]),V([0,0,1])),circle),())
        self.assertEqual(g.sphere_plane(ball,(V([0,0,5]),V([0,0,1])))[2],0)
        self.assertEqual(g.sphere_sphere(ball,(V([10,0,0]),Rational(5)))[2],0)
        for p in [V([0,0,6]),V([0,0,-6])]:
            with self.assertRaises(ValueError): g.sphere_plane(ball,(p,V([0,0,1])))
        with self.assertRaises(ValueError): g.sphere_sphere(ball,ball)
        with self.assertRaises(ValueError): g.circumcircle(V([0,0,0]),axis,2*axis)
        with self.assertRaises(ValueError): g.pick((),0)

    def test_vector_composition_and_circle_creation(self):
        graph=plan([point("A",1,2,3),point("B",4,6,3),node("V","vector_between",("A","B")),
            node("U","unit_vector",("V",)),node("L","length",values=("10",)),
            node("W","vector_length",("V","L")),node("C","translate",("A","W")),
            node("N","vector",values=("0","0","1")),node("K","cross",("V","N")),
            node("Circle","circle",("A","K","L"))],["U","W","C","Circle"])
        out=run(graph)["outputs"]
        self.assertEqual(out["U"]["exact"],["3/5","4/5","0"])
        self.assertEqual(out["C"]["exact"],["7","10","3"])
        with self.assertRaises(ValueError): g.angle(V([0,0,0]),V([1,0,0]))
        with self.assertRaises(ValueError): g.sphere(V([0,0,0]),0)
        with self.assertRaises(ConstructionError): run(plan([node("L","length",values=("-1",))],["L"]))

    def test_projected_circle_matches_exact_geometry(self):
        result=run(EXAMPLES["sphere-section-chord"][1])
        frame=next(f for f in result["scene"]["steps"] if f["operation"]["id"]=="C")
        for view in frame["views"]:
            curve=view["strokes"][-1]
            self.assertEqual(len(curve["points"]),145)
            for p in curve["points"]:
                if view["id"]=="top": self.assertAlmostEqual(p.x*p.x+p.y*p.y,16,places=10)
                else: self.assertAlmostEqual(p.y,-3,places=10)
        final=run(EXAMPLES["two-spheres-circle"][1])["scene"]["steps"][-1]
        # Both sphere outlines survive the graph; adding a second body must not erase the first.
        front=next(v for v in final["views"] if v["id"]=="front")
        for stroke, cx in zip(front["strokes"][:2],[-6,0]):
            for p in stroke["points"]: self.assertAlmostEqual((p.x-cx)**2+p.y**2,25,places=9)

    def test_radical_intersections_feed_existing_operations_and_svg(self):
        graph=plan([point("O",0,0,0),point("P",1,0,0),node("N","vector",values=("1","1","1")),
            node("Plane","plane_normal",("P","N")),node("R","length",values=("5",)),
            node("S","sphere",("O","R")),node("C","sphere_plane",("S","Plane")),
            node("H","circle_center",("C",)),node("V","vector",values=("1","-1","0")),
            node("L","parallel_line",("H","V")),node("X","line_circle",("L","C")),
            node("A","first_point",("X",)),node("B","second_point",("X",)),
            node("M","midpoint",("A","B")),node("F","foot_plane",("O","Plane"))],
            ["C","M","F"],[("on",["A","S"]),("on",["A","Plane"]),("equal",["M","F"])])
        result=run(graph)
        self.assertEqual(result["outputs"]["M"]["exact"],["1/3"]*3)
        frame=next(f for f in result["scene"]["steps"] if f["operation"]["id"]=="C")
        views={v["id"]:v for v in frame["views"]}
        for front,top in zip(views["front"]["strokes"][-1]["points"],views["top"]["strokes"][-1]["points"]):
            x,y,z=-front.x,top.y,-front.y
            self.assertAlmostEqual(front.x,top.x,places=11)
            self.assertAlmostEqual(x+y+z,1,places=10)
            self.assertAlmostEqual(x*x+y*y+z*z,25,places=10)


if __name__=="__main__": unittest.main()
