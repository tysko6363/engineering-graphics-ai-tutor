"""Sphere against the lateral wall and end disks of a finite circular cylinder."""
from dataclasses import dataclass
from math import atan2, ceil, cos, sin, sqrt, tau

import numpy as np
from numpy.polynomial import Polynomial

from .surface_intersection import EPS, _angles, point_key, stitch_curves


@dataclass(frozen=True)
class Sphere:
    center: np.ndarray
    radius: float

    def contains(self, point):
        return abs(float(np.linalg.norm(point-self.center))-self.radius) <= EPS

    def occludes(self, point, ray):
        offset = point-self.center
        b = float(offset @ ray)
        d = b*b + self.radius**2 - float(offset @ offset)
        if d <= EPS*self.radius:
            return False
        root = sqrt(d)
        return -b+root-max(-b-root,EPS) > EPS


def events(values):
    result = [0.]
    for t in sorted(t % tau for t in values):
        if t-result[-1] > 1e-11 and tau-t > 1e-11:
            result.append(t)
    return [*result,tau]


def harmonic(a,b,target):
    amplitude = np.hypot(a,b)
    if amplitude <= 1e-13:
        return ()
    shift = atan2(b,a)
    return tuple(t+shift for t in _angles(target/amplitude,False))


def trace(fn, breaks, paths, isolated):
    for t in breaks:
        if (p := fn(t)) is not None:
            isolated[point_key(p)] = p
    for a,b in zip(breaks,breaks[1:]):
        if fn((a+b)/2) is None:
            continue
        n = max(2,ceil((b-a)*360/tau))
        path = tuple(fn(a+(b-a)*i/n) for i in range(n+1))
        if any(p is None for p in path):
            raise ArithmeticError("Не вдалося обчислити межу гілки перетину.")
        paths.append(path)


class SphereCylinderIntersection:
    def __init__(self, sphere, cylinder, include_caps=True):
        self.sphere,self.cylinder,self.include_caps = sphere,cylinder,include_caps
        axis = cylinder.axis
        offset = sphere.center-cylinder.base
        self.s0 = float(offset @ axis)
        radial = offset-self.s0*axis
        self.d = float(np.linalg.norm(radial))
        if self.d <= 1e-12:
            seed = np.eye(3)[np.argmin(abs(axis))]
            radial = seed-float(seed @ axis)*axis
        self.u = radial/np.linalg.norm(radial)
        self.v = np.cross(axis,self.u)
        r,R = cylinder.radius,sphere.radius
        self.A = R*R-self.d*self.d-r*r
        self.B = 2*self.d*r
        self.tol = 32*np.finfo(float).eps*max(1.,R*R,self.d*self.d,r*r,self.s0*self.s0)
        self.signs = (1,) if self.B <= self.tol and abs(self.A) <= self.tol else (-1,1)

    def ring(self,t):
        c = self.cylinder
        return c.base+c.radius*(cos(t)*self.u+sin(t)*self.v)

    def contains_cylinder(self,p):
        c = self.cylinder
        if c.contains_side(p):
            return True
        if not self.include_caps:
            return False
        q = p-c.base
        s = float(q @ c.axis)
        return min(abs(s),abs(s-c.height)) <= EPS and np.linalg.norm(q-s*c.axis) <= c.radius+EPS

    def validate(self,p):
        if not self.sphere.contains(p) or not self.contains_cylinder(p):
            raise ArithmeticError("Точка не належить обом скінченним поверхням.")
        return p

    def side(self,t,sign):
        c = self.cylinder
        delta = self.A+self.B*cos(t)
        if delta < -self.tol:
            return None
        s = self.s0+sign*sqrt(delta if delta > self.tol else 0.)
        if not -EPS <= s <= c.height+EPS:
            return None
        return self.validate(self.ring(t)+s*c.axis)

    def cap(self,s):
        """The sphere section in the cap plane, clipped to the disk."""
        c = self.cylinder
        square = self.sphere.radius**2-(s-self.s0)**2
        if square < -self.tol:
            return None
        radius = sqrt(square if square>self.tol else 0.)
        center = self.sphere.center+(s-self.s0)*c.axis
        if self.d <= EPS and abs(radius-c.radius)<=EPS:
            return None  # The side already includes the coincident rim.
        a,b = self.d**2+radius**2-c.radius**2, 2*self.d*radius

        def point(t):
            if a+b*cos(t)>self.tol:
                return None
            return self.validate(center+radius*(cos(t)*self.u+sin(t)*self.v))

        return point,events(_angles(-a/b,False) if b>self.tol else ()),center,radius

    def side_breaks(self):
        c = self.cylinder
        roots = []
        if self.B>self.tol:
            for delta in (0.,self.s0**2,(c.height-self.s0)**2):
                roots.extend(_angles((delta-self.A)/self.B,False))
        return events(roots)

    def junctions(self):
        if self.B<=self.tol:
            return []
        c=self.cylinder
        points={}
        for angle in self.side_breaks():
            for sign in self.signs:
                if (p:=self.side(angle,sign)) is None:
                    continue
                s=(p-c.base)@c.axis
                if abs(self.A+self.B*cos(angle))<=self.tol or min(abs(s),abs(s-c.height))<=EPS:
                    points[point_key(p)]=p
        return list(points.values())

    def curves(self):
        c = self.cylinder
        breaks = self.side_breaks()
        paths,isolated = [],{}
        for sign in self.signs:
            trace(lambda t:self.side(t,sign),breaks,paths,isolated)
        if self.include_caps:
            for s in (0.,c.height):
                if not (cap := self.cap(s)):
                    continue
                point,breaks,_,radius = cap
                if radius<=EPS:
                    if (p := point(0.)) is not None:
                        isolated[point_key(p)] = p
                else:
                    trace(point,breaks,paths,isolated)
        return stitch_curves(paths,isolated)

    def level_side_points(self,z):
        c = self.cylinder
        a,b = c.radius*self.u[2], c.radius*self.v[2]
        if abs(c.axis[2]) <= 1e-12:
            angles = harmonic(a,b,z-c.base[2])
        else:
            # With q=tan(t/2), substitute the plane's axial coordinate into
            # (s-s0)^2=A+B*cos(t). Multiplying by (1+q²)² gives a quartic.
            den = Polynomial([1,0,1])
            C,S = Polynomial([1,0,-1]),Polynomial([0,2])
            axial = (z-c.base[2]-c.axis[2]*self.s0)*den-a*C-b*S
            polynomial = axial**2-c.axis[2]**2*(self.A*den+self.B*C)*den
            if max(abs(polynomial.coef))<=self.tol:
                angles = (0.,tau/4,tau/2,3*tau/4)
            else:
                angles = [tau/2,*[2*atan2(q.real,1) for q in polynomial.roots() if abs(q.imag)<1e-7]]
        return [p for t in angles for sign in self.signs if (p:=self.side(t,sign)) is not None
                and abs(p[2]-z)<2e-6]

    def level_cap_points(self,z):
        if not self.include_caps:
            return []
        result=[]
        for s in (0.,self.cylinder.height):
            if not (cap:=self.cap(s)):
                continue
            point,_,center,radius=cap
            a,b=radius*self.u[2],radius*self.v[2]
            angles=harmonic(a,b,z-center[2])
            if np.hypot(a,b)<1e-12 and abs(z-center[2])<EPS:
                angles=cap[1]
            result.extend(p for t in angles if (p:=point(t)) is not None)
        return result

    def level_cylinder(self,z):
        """Finite lateral traces on the actual horizontal plane."""
        c = self.cylinder
        a,b = c.radius*self.u[2],c.radius*self.v[2]
        az = c.axis[2]
        if abs(az)<=1e-12:
            paths = [tuple(self.ring(t)+s*c.axis for s in (0.,c.height))
                     for t in sorted(set(round(t%tau,12) for t in harmonic(a,b,z-c.base[2])))]
        else:
            def at(t):
                s = (z-c.base[2]-a*cos(t)-b*sin(t))/az
                return self.ring(t)+s*c.axis
            cuts = events(t for s in (0.,c.height) for t in harmonic(a,b,z-c.base[2]-az*s))
            paths=[tuple(at(t) for t in np.linspace(lo,hi,max(3,ceil(144*(hi-lo)/tau))+1))
                   for lo,hi in zip(cuts,cuts[1:]) if -EPS <= (at((lo+hi)/2)-c.base) @ c.axis <= c.height+EPS]
        if self.include_caps:
            # The horizontal plane also cuts the flat end disks in chords.
            planar=np.hypot(self.u[2],self.v[2])
            if planar>1e-12:
                direction=(self.u*self.u[2]+self.v*self.v[2])/planar
                across=np.cross(c.axis,direction)
                for s in (0.,c.height):
                    center=c.base+s*c.axis
                    depth=(z-center[2])/planar
                    if abs(depth)<c.radius:
                        half=sqrt(c.radius**2-depth**2)
                        paths.append(tuple(center+depth*direction+sign*half*across for sign in (-1,1)))
        return paths
