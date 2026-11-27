"""Composable exact curve operations. Inputs are already validated SymPy objects."""
from sympy import Abs, ImmutableMatrix, acos, asin, pi, simplify, sqrt


def need(ok, message):
    if not ok:
        raise ValueError(message)


def zero(value):
    return simplify(value)==0


def direction(v):
    need(any(not zero(t) for t in v),"Нульовий напрям не визначає пряму, коло або кут.")
    return v


def sphere(center, radius):
    need(radius>0,"Радіус сфери має бути додатним.")
    return center,radius


def circle(center, normal, radius):
    direction(normal)
    need(radius>=0,"Радіус кола не може бути від’ємним.")
    return center,normal,radius


def sphere_plane(ball, plane):
    center,r=ball
    p,n=plane
    height=n.dot(center-p)/n.dot(n)
    foot=center-height*n
    r2=simplify(r*r-height*height*n.dot(n))
    need(r2>=0,"Площина не перетинає сферу: дійсного кола немає.")
    return foot,n,sqrt(r2)


def circumcircle(a,b,c):
    u,v=b-a,c-a
    n=u.cross(v)
    need(any(n),"Три точки кола збігаються або лежать на одній прямій.")
    offset=(u.dot(u)*v.cross(n)+v.dot(v)*n.cross(u))/(2*n.dot(n))
    return a+offset,n,sqrt(simplify(offset.dot(offset)))


def line_sphere(line, ball):
    p,d=line
    center,r=ball
    w=p-center
    a,b,c=d.dot(d),d.dot(w),w.dot(w)-r*r
    discriminant=simplify(b*b-a*c)
    if discriminant<0:
        return ()
    root=sqrt(discriminant)
    parameters=[-b/a] if zero(discriminant) else [(-b-root)/a,(-b+root)/a]
    return tuple((p+t*d).applyfunc(simplify) for t in parameters)


def on_circle(point, ring):
    center,n,r=ring
    return zero(n.dot(point-center)) and zero((point-center).dot(point-center)-r*r)


def line_circle(line, ring):
    p,d=line
    center,n,r=ring
    denominator=simplify(n.dot(d))
    if not zero(denominator):
        point=p+d*(n.dot(center-p)/denominator)
        return (point.applyfunc(simplify),) if on_circle(point,ring) else ()
    if not zero(n.dot(p-center)):
        return ()
    return line_sphere(line,(center,r))


def circle_circle(first, second):
    c,n,r=first
    q,m,s=second
    d=n.cross(m)
    if any(d):
        p=(m.cross(d)*n.dot(c)+d.cross(n)*m.dot(q))/d.dot(d)
        return tuple(p for p in line_circle((p,d),first) if on_circle(p,second))
    if not zero(n.dot(q-c)):
        return ()
    v=q-c
    distance2=simplify(v.dot(v))
    if zero(distance2):
        if not zero(r-s):
            return ()
        need(r==0,"Кола збігаються: перетин не є скінченною множиною точок.")
        return (c,)
    along=(r*r-s*s+distance2)/(2*distance2)
    center=c+along*v
    height2=simplify(r*r-along*along*distance2)
    if height2<0:
        return ()
    if zero(height2):
        return (center.applyfunc(simplify),)
    across=n.cross(v)
    offset=across*sqrt(height2/across.dot(across))
    return ((center-offset).applyfunc(simplify),(center+offset).applyfunc(simplify))


def sphere_sphere(first,second):
    c,r=first
    q,s=second
    n=q-c
    distance2=n.dot(n)
    need(distance2!=0,"Концентричні сфери не визначають єдиного кола перетину.")
    factor=(r*r-s*s+distance2)/(2*distance2)
    return sphere_plane(first,(c+factor*n,n))


def pick(points,index):
    need(len(points)>index,f"У перетині немає точки з номером {index+1}.")
    return points[index]


def angle(u,v):
    direction(u)
    direction(v)
    return simplify(180*acos(simplify(u.dot(v)/sqrt(u.dot(u)*v.dot(v))))/pi)


def normalize(v):
    direction(v)
    return v/sqrt(v.dot(v))


def common_perpendicular(first, second):
    """The segment between two skew lines that is perpendicular to both; its length is their distance."""
    p, d = first
    q, e = second
    direction(d)
    direction(e)
    normal = d.cross(e)
    need(any(not zero(t) for t in normal),
         "Прямі паралельні: спільний перпендикуляр не єдиний. Відстань між паралельними прямими "
         "дорівнює відстані від будь-якої точки однієї до другої — це мета distance(point, line).")
    w = p - q
    a, b, c, s, t = d.dot(d), d.dot(e), e.dot(e), d.dot(w), e.dot(w)
    gap = a*c - b*b
    start = p + d*((b*t - c*s)/gap)
    end = q + e*((a*t - b*s)/gap)
    need(any(not zero(x) for x in end - start),
         "Прямі перетинаються: відстань між ними нульова, спільного перпендикуляра-відрізка немає. "
         "Спільну точку дає мета intersection.")
    return start, end


def plane_perpendicular(first, second):
    """The common perpendicular of two parallel planes, dropped from the first plane's own point."""
    p, n = first
    q, m = second
    need(all(zero(t) for t in n.cross(m)),
         "Площини не паралельні: вони перетинаються, тому відстані між ними немає. Лінію перетину "
         "дає мета intersection.")
    end = p - m*(m.dot(p - q)/m.dot(m))
    need(any(not zero(x) for x in end - p), "Площини збігаються: відстань між ними нульова.")
    return p, end


def line_plane_angle(line, plane):
    """Angle between a line and its projection onto the plane: the complement of the normal angle."""
    _, d = line
    _, n = plane
    direction(d)
    direction(n)
    return simplify(180*asin(simplify(Abs(d.dot(n))/sqrt(d.dot(d)*n.dot(n))))/pi)


def acute_angle(u, v):
    """The angle between two lines (or two planes, by their normals): 0…90°, whatever the orientation."""
    direction(u)
    direction(v)
    return simplify(180*acos(simplify(Abs(u.dot(v))/sqrt(u.dot(u)*v.dot(v))))/pi)


def verify(op, args, result):
    """Independent incidence residuals, including the entire derived circle, not a sample."""
    def on_sphere(p, ball):
        c, r = ball
        return zero((p-c).dot(p-c)-r*r)

    def on_line(p, line):
        q, d = line
        return all(zero(t) for t in (p-q).cross(d))

    def circle_on_sphere(ring, ball):
        c, n, r = ring
        q, s = ball
        return all(zero(t) for t in (c-q).cross(n)) and zero((c-q).dot(c-q)+r*r-s*s)

    if op in ("line_sphere", "line_circle", "circle_circle"):
        first = on_circle if op == "circle_circle" else on_line
        second = on_sphere if op == "line_sphere" else on_circle
        return all(first(p,args[0]) and second(p,args[1]) for p in result)
    if op == "sphere_plane":
        c, n, r = result
        p, m = args[1]
        return circle_on_sphere(result,args[0]) and zero(m.dot(c-p)) and all(zero(t) for t in n.cross(m))
    if op == "sphere_sphere":
        return all(circle_on_sphere(result,ball) for ball in args)
    if op == "common_perpendicular":
        start, end = result
        gap = end - start
        return (on_line(start, args[0]) and on_line(end, args[1])
                and zero(gap.dot(args[0][1])) and zero(gap.dot(args[1][1])))
    if op == "plane_perpendicular":
        start, end = result
        (p, n), (q, m) = args
        return zero(n.dot(start - p)) and zero(m.dot(end - q)) and all(zero(t) for t in (end - start).cross(m))
    if op == "circumcircle":
        return all(on_circle(p,result) for p in args)
    return True


OPS = {
    "parallel_line":(("point","vector"),"line",lambda p,v:(p,direction(v)),
        "Через точку проведіть пряму паралельно заданому напряму косинцем."),
    "vector_between":(("point","point"),"vector",lambda p,q:q-p,
        "Напрям від першої точки до другої задає вектор."),
    "cross":(("vector","vector"),"vector",lambda u,v:direction(u.cross(v)),
        "Побудуйте напрям, перпендикулярний до обох заданих напрямів."),
    "unit_vector":(("vector",),"vector",normalize,"Нормуйте напрям, зберігаючи його орієнтацію."),
    "vector_length":(("vector","length"),"vector",lambda v,l:normalize(v)*l,
        "У заданому напрямку відкладіть задану натуральну довжину."),
    "sphere":(("point","length"),"sphere",sphere,
        "У кожній ортогональній проєкції сфери проведіть коло заданого радіуса з проєкції її центра."),
    "sphere_center":(("sphere",),"point",lambda s:s[0],"Позначте центр заданої сфери."),
    "sphere_radius":(("sphere",),"length",lambda s:s[1],"Візьміть заданий натуральний радіус сфери."),
    "circle":(("point","vector","length"),"circle",circle,
        "Коло лежить у площині через центр, перпендикулярній нормалі. Натуральний радіус відкладайте на паралельному вигляді; на похилому вигляді потрібне перенесення точок."),
    "circumcircle":(("point","point","point"),"circle",circumcircle,
        "У площині трьох точок проведіть серединні перпендикуляри до двох хорд. Їх перетин — центр кола; радіус — відстань до кожної з трьох точок."),
    "sphere_plane":(("sphere","plane"),"circle",sphere_plane,
        "Опустіть із центра сфери перпендикуляр на площину. Його основа — центр перерізу. Радіус перерізу знайдіть як катет прямокутного трикутника з гіпотенузою, рівною радіусу сфери. Дотик дає одну точку."),
    "sphere_sphere":(("sphere","sphere"),"circle",sphere_sphere,
        "Центр кола перетину лежить на лінії центрів сфер. Площина кола перпендикулярна цій лінії; відкладіть обчислене положення центра й радіус у цій площині."),
    "circle_center":(("circle",),"point",lambda c:c[0],"Позначте центр раніше побудованого кола."),
    "circle_radius":(("circle",),"length",lambda c:c[2],"Перевірте натуральний радіус раніше побудованого кола."),
    "segment_length":(("segment",),"length",lambda s:sqrt((s[1]-s[0]).dot(s[1]-s[0])),
        "Знайдіть натуральну довжину відрізка за різницями координат його кінців."),
    "line_direction":(("line",),"vector",lambda line:line[1],"Візьміть напрямний вектор прямої."),
    "plane_normal_vector":(("plane",),"vector",lambda plane:plane[1],"Візьміть нормальний вектор площини."),
    "line_sphere":(("line","sphere"),"points",line_sphere,
        "Проведіть площину через пряму і центр сфери. На її натуральному вигляді перетніть пряму з великим колом сфери. Можливі дві точки, один дотик або відсутність перетину."),
    "line_circle":(("line","circle"),"points",line_circle,
        "Спочатку звірте положення прямої відносно площини кола. Спільна точка має лежати і на прямій, і на колі; видимий перетин проєкцій сам по собі цього не доводить."),
    "circle_circle":(("circle","circle"),"points",circle_circle,
        "Для кіл в одній площині знайдіть спільну хорду; для різних площин спочатку побудуйте їхню лінію перетину. Залиште лише точки, які належать обом колам."),
    "first_point":(("points",),"point",lambda p:pick(p,0),
        "Виберіть першу позначену точку перетину; порядок задано операцією, а не припущенням про її видимість."),
    "second_point":(("points",),"point",lambda p:pick(p,1),
        "Виберіть другу позначену точку перетину. При дотику другої точки немає."),
    "angle":(("vector","vector"),"angle",angle,
        "Кут між напрямами вимірюйте в їхній спільній площині на натуральному вигляді, а не на довільній проєкції."),
    "common_perpendicular":(("line","line"),"segment",common_perpendicular,
        "Спосіб заміни площин: зробіть одну пряму проєціювальною — вона вироджується в точку. З цієї точки "
        "опустіть перпендикуляр на другу пряму: він і є спільним перпендикуляром у натуральну величину."),
    "plane_perpendicular":(("plane","plane"),"segment",plane_perpendicular,
        "Із точки першої площини опустіть перпендикуляр на другу. Для паралельних площин він перпендикулярний "
        "до обох, тому його натуральна довжина — відстань між ними."),
    "line_plane_angle":(("line","plane"),"angle",line_plane_angle,
        "Кут між прямою і площиною — це кут між прямою та її проєкцією на площину. Його зручно знайти як "
        "доповнення до 90° кута між прямою та нормаллю площини."),
    "line_line_angle":(("line","line"),"angle",lambda a,b:acute_angle(a[1],b[1]),
        "Кут між прямими — гострий кут між їхніми напрямами; для мимобіжних прямих проведіть через точку однієї "
        "пряму, паралельну другій, і виміряйте кут на натуральному вигляді їхньої площини."),
    "plane_plane_angle":(("plane","plane"),"angle",lambda a,b:acute_angle(a[1],b[1]),
        "Кут між площинами — гострий кут між їхніми нормалями: проведіть з довільної точки перпендикуляри до обох "
        "площин і виміряйте кут між ними на натуральному вигляді."),
    "line_point":(("line",),"point",lambda line:line[0],
        "Візьміть точку, через яку задано пряму: будь-яка її точка годиться, бо пряма паралельна іншому об'єкту."),
    "reflect_plane":(("point","plane"),"point",lambda p,plane:p-2*plane[1]*(plane[1].dot(p-plane[0])/plane[1].dot(plane[1])),
        "Опустіть перпендикуляр на площину й продовжте його за основу на таку саму відстань."),
}
