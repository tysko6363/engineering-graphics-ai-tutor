/* Screen-space labels. Keep the font fixed and omit only labels with no safe slot. */
function layoutLabels(groups, region, segments, measure, limit) {
  const placed = [];
  function hit(a, b, box) {
    let lo = 0, hi = 1;
    for (let axis = 0; axis < 2; axis++) {
      const delta = b[axis] - a[axis];
      if (!delta) {
        if (a[axis] < box[axis] || a[axis] > box[axis+2]) return false;
      } else {
        const u = (box[axis]-a[axis])/delta, v = (box[axis+2]-a[axis])/delta;
        lo = Math.max(lo,Math.min(u,v)); hi = Math.min(hi,Math.max(u,v));
        if (lo > hi) return false;
      }
    }
    return true;
  }
  for (const group of groups) {
    if (placed.length >= limit) break;
    const [x,y] = group.at, width = measure(group.text);
    let found = false;
    for (const gap of [6, 11, 17, 26]) {
      for (const [ox,oy] of [[gap,-gap],[-width-gap,-gap],[gap,gap+12],[-width-gap,gap+12],[-width/2,-gap],[-width/2,gap+12]]) {
        const px=x+ox, py=y+oy, box=[px-3,py-16,px+width+4,py+5];
        const overlaps=other=>box[0]<other[2] && box[2]>other[0] && box[1]<other[3] && box[3]>other[1];
        if (box[0]<region[0] || box[1]<region[1] || box[2]>region[2] || box[3]>region[3]
            || placed.some(label=>overlaps(label.box)) || segments.some(([a,b])=>hit(a,b,box))) continue;
        const leader=gap>=11 ? [Math.min(Math.max(x,box[0]),box[2]),Math.min(Math.max(y,box[1]),box[3])] : null;
        if (leader && placed.some(label=>hit(group.at,leader,label.box))) continue;
        placed.push({...group, x:px, y:py, box, leader});
        found = true;
        break;
      }
      if (found) break;
    }
  }
  return placed;
}
