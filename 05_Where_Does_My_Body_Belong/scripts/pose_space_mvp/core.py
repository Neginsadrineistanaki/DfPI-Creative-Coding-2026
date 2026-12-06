"""Confidence-aware pose features and reversible architectural parameters."""
import math

THRESHOLD = .25
REQUIRED = (5, 6, 9, 10, 11, 12, 13, 14, 15, 16)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def features(points, confidence):
    def point(i):
        if i >= len(points) or confidence[i] < THRESHOLD:
            raise ValueError('Show both wrists, shoulders, hips, knees and ankles in the frame.')
        return points[i]
    for i in REQUIRED:
        point(i)
    mid = lambda a,b: [(point(a)[j]+point(b)[j])/2 for j in (0,1)]
    shoulder, hip = mid(5,6), mid(11,12)
    torso = math.dist(shoulder, hip)
    if torso < 10:
        raise ValueError('Move closer: the torso is too small to measure reliably.')
    def bend(a,b,c):
        u=[point(a)[j]-point(b)[j] for j in (0,1)]
        v=[point(c)[j]-point(b)[j] for j in (0,1)]
        den=math.hypot(*u)*math.hypot(*v)
        if den < 1: raise ValueError('Knee geometry is not measurable.')
        return 180-math.degrees(math.acos(clamp(sum(x*y for x,y in zip(u,v))/den,-1,1)))
    visible=[p for p,c in zip(points,confidence) if c>=THRESHOLD]
    height=max(p[1] for p in visible)-min(p[1] for p in visible)
    arms=[math.degrees(math.atan2(point(w)[0]-point(s)[0],point(w)[1]-point(s)[1])) for s,w in ((5,9),(6,10))]
    return dict(arm_span_torso_ratio=math.dist(point(9),point(10))/torso,
        body_height_torso_ratio=height/torso,
        torso_tilt_deg=math.degrees(math.atan2(shoulder[0]-hip[0],hip[1]-shoulder[1])),
        leg_bend_deg=(bend(11,13,15)+bend(12,14,16))/2,
        arm_angles_deg=arms, visible_keypoints=len(visible),
        measurement_basis='2D image proportions; not physical height or depth')

def parameters(f):
    return dict(width_m=round(clamp(1.6+.75*f['arm_span_torso_ratio'],2.0,5.5),3),
        height_m=round(clamp(2.6*f['body_height_torso_ratio']/3.2,2.1,4.0),3),
        path_angle_deg=round(clamp(f['torso_tilt_deg'],-30,30),3),
        floor_rise_m=round(clamp(f['leg_bend_deg']/150*.24,0,.24),3))

def masked_distance(a,b,ca,cb):
    ids=[i for i in range(min(len(ca),len(cb),17)) if ca[i]>=THRESHOLD and cb[i]>=THRESHOLD]
    if len(ids)<10 or not all(i in ids for i in (5,6,11,12)):
        return math.inf
    return math.sqrt(sum((a[2*i+j]-b[2*i+j])**2 for i in ids for j in (0,1))/(2*len(ids)))

def explain(user, reference):
    metrics=[('torso angle',abs(user['torso_tilt_deg']-reference['torso_tilt_deg']), '°'),
             ('leg bend',abs(user['leg_bend_deg']-reference['leg_bend_deg']), '°'),
             ('arm position',sum(abs(a-b) for a,b in zip(user['arm_angles_deg'],reference['arm_angles_deg']))/2,'°')]
    metrics.sort(key=lambda x:x[1])
    return '; '.join(f'{name}: {difference:.1f}{unit} difference' for name,difference,unit in metrics[:2])+'. Similarity measures 2D pose, not identity.'
