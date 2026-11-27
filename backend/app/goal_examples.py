"""Problems contain givens and goals, never precomputed solution graphs."""
from .construction_examples import node, point
from .goal_planner import Problem


def goal(id,relation,*args):
    return {"id":id,"relation":relation,"args":list(args)}


EXAMPLES = {
    "point-plane-distance": ("Знайдіть відстань від A(2,3,7) до площини z=2.",Problem.model_validate({
        "givens":[point("A",2,3,7),point("O",0,0,2),node("N","vector",values=("0","0","1")),
                  node("P","plane_normal",("O","N"))],
        "goals":[goal("D","distance","A","P")]})),
    "sphere-section-radius": ("Сфера R5, центр (0,0,0). Знайдіть центр і радіус перерізу z=3 та відстань від центра сфери до центра перерізу.",Problem.model_validate({
        "givens":[point("O",0,0,0),node("R","length",values=("5",)),node("S","sphere",("O","R")),
                  point("P",0,0,3),node("N","vector",values=("0","0","1")),node("Plane","plane_normal",("P","N"))],
        "goals":[goal("H","center","S","Plane"),goal("Radius","radius","S","Plane"),
                 goal("D","distance","O","Plane")]})),
    "nearest-line-of-planes": ("Знайдіть відстань від A(8,-1,7) до лінії перетину площин x=2 та y=3.",Problem.model_validate({
        "givens":[point("O",2,3,0),point("A",8,-1,7),node("NX","vector",values=("1","0","0")),
                  node("NY","vector",values=("0","1","0")),node("P","plane_normal",("O","NX")),
                  node("Q","plane_normal",("O","NY"))],
        "goals":[goal("D","distance","A","P","Q")]})),
    "sphere-section-chord": ("Сфера R5, площина z=3. Знайдіть довжину хорди перерізу вздовж осі x через (0,0,3).",Problem.model_validate({
        "givens":[point("O",0,0,0),node("R","length",values=("5",)),node("S","sphere",("O","R")),
                  point("P",0,0,3),node("N","vector",values=("0","0","1")),node("Plane","plane_normal",("P","N")),
                  point("A",-10,0,3),point("B",10,0,3),node("Axis","line",("A","B"))],
        "goals":[goal("Chord","section_chord_length","S","Plane","Axis")]})),
    "skew-lines-distance": ("Знайдіть відстань між мимобіжними прямими AB: A(0,0,0), B(10,0,0) та CD: C(0,3,4), D(0,8,4).",Problem.model_validate({
        "givens":[point("A",0,0,0),point("B",10,0,0),point("C",0,3,4),point("D",0,8,4),
                  node("AB","line",("A","B")),node("CD","line",("C","D"))],
        "goals":[goal("D1","distance","AB","CD")]})),
    "parallel-planes-distance": ("Знайдіть відстань між паралельними площинами x+2y+2z=0 та x+2y+2z=9.",Problem.model_validate({
        "givens":[point("O",0,0,0),point("Q",9,0,0),node("N","vector",values=("1","2","2")),
                  node("P","plane_normal",("O","N")),node("R","plane_normal",("Q","N"))],
        "goals":[goal("D","distance","P","R")]})),
    "line-plane-angle": ("Знайдіть кут між прямою AB: A(0,0,0), B(1,1,0) та площиною z=0, і між прямою AC: C(0,1,1) та тією самою площиною.",Problem.model_validate({
        "givens":[point("A",0,0,0),point("B",1,1,0),point("C",0,1,1),node("N","vector",values=("0","0","1")),
                  node("AB","line",("A","B")),node("AC","line",("A","C")),node("H","plane_normal",("A","N"))],
        "goals":[goal("alpha","angle","AB","H"),goal("beta","angle","AC","H")]})),
    "parallel-lines-distance": ("Знайдіть відстань між паралельними прямими AB: A(0,0,0), B(10,0,0) та CD: C(0,3,4), D(10,3,4).",Problem.model_validate({
        "givens":[point("A",0,0,0),point("B",10,0,0),point("C",0,3,4),point("D",10,3,4),
                  node("AB","line",("A","B")),node("CD","line",("C","D"))],
        "goals":[goal("d","distance","AB","CD")]})),
    "line-plane-distance": ("Знайдіть відстань від прямої CD: C(0,3,4), D(10,3,4) до площини z=0.",Problem.model_validate({
        "givens":[point("O",0,0,0),point("C",0,3,4),point("D",10,3,4),node("N","vector",values=("0","0","1")),
                  node("CD","line",("C","D")),node("H","plane_normal",("O","N"))],
        "goals":[goal("d","distance","CD","H")]})),
    "line-line-angle": ("Знайдіть кут між мимобіжними прямими AB: A(0,0,0), B(1,0,0) та CD: C(0,0,5), D(-1,1,5).",Problem.model_validate({
        "givens":[point("A",0,0,0),point("B",1,0,0),point("C",0,0,5),point("D",-1,1,5),
                  node("AB","line",("A","B")),node("CD","line",("C","D"))],
        "goals":[goal("phi","angle","AB","CD")]})),
    "plane-plane-angle": ("Знайдіть кут між площинами z=0 та y+z=0.",Problem.model_validate({
        "givens":[point("O",0,0,0),node("N","vector",values=("0","0","1")),node("M","vector",values=("0","-1","-1")),
                  node("P","plane_normal",("O","N")),node("R","plane_normal",("O","M"))],
        "goals":[goal("phi","angle","P","R")]})),
    "line-projection": ("Побудуйте проєкцію прямої CD: C(0,0,4), D(4,3,8) на площину z=0.",Problem.model_validate({
        "givens":[point("O",0,0,0),point("C",0,0,4),point("D",4,3,8),node("N","vector",values=("0","0","1")),
                  node("CD","line",("C","D")),node("H","plane_normal",("O","N"))],
        "goals":[goal("l","projection","CD","H")]})),
}
