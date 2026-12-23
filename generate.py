"""Generate a small, original FK example in BVH. Python standard library only.
Coordinates before export: centimetres, Y up, +Z in front, +X subject's left.
Angles: degrees. Run from a clean folder, e.g. python3 generate.py --out example.
"""
from math import asin, atan2, cos, degrees, radians, sin, tau
import argparse
import csv
from pathlib import Path
from gait import timing, solve_knee

FPS = 30
LENGTH = {'walk':32, 'run':20, 'mix':396}
SPINE = ('L5','L4','L3','L2','L1','lower_chest','mid_chest','chest')
# Direction at each level relative to the pelvis-to-chest rotation difference.
SHARE = (.09, .16, .235, .31, .39, .55, .775, 1.)
# Hand-authored examples. Phase, thigh flexion, knee flexion, rearfoot pitch.
# Positive foot pitch points down. The final row closes the cycle.
WALK = [(0,22,5,-17),(.10,21,16,0),(.18,13,14,0),(.33,-5,5,0),
        (.47,-14,9,7),(.50,-14,14,12),(.59375,-2,44,54),
        (.69,13,62,49),(.78,24,55,24),(.88,25,19,-10),(.96,23,5,-19),
        (1,22,5,-17)]
RUN = [(0,24,19,-6),(.08,22,37,0),(.15,19,44,2),(.24,6,37,14),
       (.35,-11,26,49),(.43,-9,52,70),(.5,0,76,85),(.65,27,98,76),
       (.75,40,75,32),(.86,34,29,-5),(.94,26,17,-10),(1,24,19,-6)]

def mix(a,b,w):
    return a+(b-a)*w

def sample(rows,t):
    """Piecewise cubic interpolation; flat tangent at a change of direction."""
    t %= 1
    i = next(j for j in range(len(rows)-1) if rows[j+1][0] >= t)
    a,b = rows[i],rows[i+1]
    h = b[0]-a[0]
    s = (t-a[0])/h
    def tangent(j,k):
        j %= len(rows)-1
        p,q,r = rows[j-1] if j else rows[-2],rows[j],rows[j+1]
        u = (q[k]-p[k])/(q[0]-p[0]+(j==0))
        v = (r[k]-q[k])/(r[0]-q[0])
        return 2*u*v/(u+v) if u*v>0 else 0.
    def cubic(k):
        return (mix(a[k],b[k],s*s*(3-2*s))+
                h*s*(1-s)*((1-s)*tangent(i,k)-s*tangent(i+1,k)))
    return tuple(cubic(k) for k in range(1,len(a)))

# Column-vector rotations. The exported relative angles are Z, Y, X.
def transpose(m):
    return tuple(zip(*m))

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def matvec(m,v):
    return tuple(dot(r,v) for r in m)

def mul(m,n):
    return tuple(matvec(transpose(n),r) for r in m)

def rotation(x=0.,y=0.,z=0.):
    x,y,z = map(radians,(x,y,z))
    a,b,c,d,e,f = cos(x),sin(x),cos(y),sin(y),cos(z),sin(z)
    return ((e*c, e*d*b-f*a, e*d*a+f*b),
            (f*c, f*d*b+e*a, f*d*a-e*b),(-d,c*b,c*a))

def euler(m):
    return tuple(map(degrees,(atan2(m[1][0],m[0][0]),
           asin(max(-1.,min(1.,-m[2][0]))),atan2(m[2][1],m[2][2]))))

def skeleton():
    # Each record stores parent, offset and optional end site.
    tree = {'hips':(None,(0,0,0),None)}
    prev = 'hips'
    for j,length in zip(SPINE,(10,4,4,4,4,5,8,8)):
        tree[j]=(prev,(0,length,0),None)
        prev=j
    tree['neck']=('chest',(0,7,0),None)
    tree['head']=('neck',(0,6,0),(0,18,0))
    for s,k in ((1,'.L'),(-1,'.R')):
        tree['clavicle'+k]=('chest',(2*s,0,0),None)
        tree['upper_arm'+k]=('clavicle'+k,(12*s,0,0),None)
        tree['forearm'+k]=('upper_arm'+k,(0,-25,0),None)
        tree['hand'+k]=('forearm'+k,(0,-22,0),(0,-10,0))
        tree['thigh'+k]=('hips',(s*7.5,0,0),None)
        tree['shin'+k]=('thigh'+k,(0,-40,0),None)
        tree['foot'+k]=('shin'+k,(0,-36,0),None)
        tree['toe'+k]=('foot'+k,(0,-9,14),(0,0,8))
    return tree

TREE=skeleton()

def pose(frame,mode='mix'):
    if mode=='mix':
        cycles,upper,lower=timing(frame)
    else:
        cycles=frame/LENGTH[mode]
        upper=lower=float(mode=='run')
    p=cycles%1
    a=p*tau
    yaw=-mix(4.8,6.3,lower)*cos(a+.2)
    roll=3.2*sin(a+.45)
    chest=mix(4.3,7.2,upper)*cos(a-.25)
    lean=mix(3.,7.5,upper)  # +X rotates the up axis toward +Z (forward).
    root_x=mix(2.3,1.25,lower)*sin(a+.35)
    world={'hips':rotation(0,yaw,roll)}
    for name,w in zip(SPINE,SHARE):
        world[name]=rotation(lean*w,mix(yaw,chest,w),mix(roll,-roll*.25,w))
    world['neck']=rotation(.55*lean,.55*chest)
    world['head']=rotation(.12*lean,.14*chest)
    # During walking the leading leg determines height. The trailing leg
    # then solves for the same floor through the double-support interval.
    knees=[]
    legs=[]
    half=p%.5
    def smooth(t):
        u=min(1.,max(0.,t))
        return u*u*(3.-2.*u)
    for s,k in ((1,'.L'),(-1,'.R')):
        phase=(p+(.5 if s<0 else 0))%1
        thigh,knee,foot=[mix(x,y,lower) for x,y in
                         zip(sample(WALK,phase),sample(RUN,phase))]

        # Global angles make the target knee bend independent of pelvic roll.
        turn=3*s
        toe=foot-.85*max(0.,foot-4)
        world['foot'+k]=rotation(foot,turn)
        world['toe'+k]=rotation(toe,turn)
        heel=matvec(world['foot'+k],(0,-9,-6))[1]
        ball=matvec(world['foot'+k],(0,-9,14))[1]
        tip=ball+matvec(world['toe'+k],(0,0,8))[1]
        depth=-min(heel,ball,tip)
        hip_y=matvec(world['hips'],TREE['thigh'+k][1])[1]
        y=40*cos(radians(thigh))+36*cos(radians(thigh-knee))
        z=40*sin(radians(thigh))+36*sin(radians(thigh-knee))
        legs.append((k,turn,phase,depth-hip_y,y,z,knee))
        back=cos(tau*phase-.19)
        arm=mix(5+16*back,13+31*back,upper)
        elbow=mix(20-10*cos(tau*phase-.52),82-16*cos(tau*phase-.61),upper)
        world['clavicle'+k]=rotation(lean,chest+2.2*cos(a-.16))
        world['upper_arm'+k]=rotation(arm,chest,11*s)
        world['forearm'+k]=rotation(arm-elbow,chest,6*s)
        world['hand'+k]=rotation(arm-elbow+3,chest,5*s)
    lead=legs[0 if p<.5 else 1]
    rear=legs[1 if p<.5 else 0]
    height=lead[3]+lead[4]
    # Move smoothly onto the next limb. The run gets a separate vertical
    # trajectory, so neither swinging ankle is treated as a fixed support.
    height=mix(height, rear[3]+rear[4], smooth((half-.436)/.064))
    running = [(0,81.8),(.1,81.5),(.2,80.3),(.3,79.8),(.4,81.6),(.5,83.5),
               (.6,85.1),(.7,85.8),(.8,86.35),(.9,84.45),(1.,81.8)]
    height=mix(height,sample(running,2*half)[0],lower)
    gaps=[]
    for k,turn,phase,base,y,z,knee in legs:
        stance=mix(.59375,.35,lower)
        free=smooth((phase-stance)/.06)*smooth((1-phase)/.055)
        # During the transition transfer load only on the common stance.
        if 0<lower<1 and phase<.5:
            free=0.
        gap=free*max(mix(1.15,2.2,lower),height-base-y)
        down=height-base-gap
        # Two links in their local swing plane, with a small bend reserve.
        desired_knee=max(4.,knee-3.)
        reach2=40**2+36**2+2*40*36*cos(radians(desired_knee))
        if down*down>reach2:
            reach2=40**2+36**2+2*40*36*cos(radians(4))
            if down*down>reach2:
                raise ValueError('Leg cannot reach the floor. Lower the pelvis.')
        limit=(reach2-down*down)**.5
        # In double support move the trailing ankle behind the body rather
        # than forcing a large bend to absorb differences in sole shape.
        if phase>=.46 and phase<=.625:
            low2=40**2+36**2+2*40*36*cos(radians(knee+3))
            if z<0 and low2>down*down:
                z=min(z,-(low2-down*down)**.5)
        z=min(limit,max(-limit,z))
        fx,fy=solve_knee((0,down),(z,0),40,36)
        thigh=degrees(atan2(fx,down-fy))
        knee=thigh-degrees(atan2(z-fx,fy))
        world['thigh'+k]=rotation(-thigh,turn)
        world['shin'+k]=rotation(knee-thigh,turn)
        knees.append(knee)
        gaps.append(gap)
    relative={}
    for n,(parent,offset,_) in TREE.items():
        ref=world[parent] if parent else rotation()
        relative[n]=euler(mul(transpose(ref),world[n]))
    return (root_x,height,0.),relative,[cycles,upper,lower,*knees,*gaps]

def hierarchy():
    lines=['HIERARCHY']; order=[]
    def emit(name,depth):
        parent,offset,tip=TREE[name]
        prefix='  '*depth
        order.append(name)
        def append(line):
            lines.append(prefix+line)
        append(('JOINT ' if parent else 'ROOT ')+name)
        append('{')
        append('  OFFSET '+' '.join(map(str,offset)))
        channels='3 ' if parent else '6 Xposition Yposition Zposition '
        append('  CHANNELS '+channels+'Zrotation Yrotation Xrotation')
        for child,(p,_,_) in TREE.items():
            if p==name:
                emit(child,depth+1)
        if tip:
            append('  End Site')
            append('  {')
            append('    OFFSET '+' '.join(map(str,tip)))
            append('  }')
        append('}')
    emit('hips',0)
    return lines,order

def export(folder,mode):
    lines,order=hierarchy()
    lines+=['MOTION','Frames: '+str(LENGTH[mode]),'Frame Time: '+str(1/FPS)]
    rows=[]
    for i in range(LENGTH[mode]):
        root,angles,metrics=pose(i,mode)
        values=list(root)+[v for n in order for v in angles[n]]
        lines.append(' '.join(f'{v:.7f}' for v in values))
        rows.append([i]+[round(x,6) for x in metrics])
    with (folder/(mode+'.bvh')).open('x',encoding='ascii') as fp:
        fp.write('\n'.join(lines)+'\n')
    with (folder/(mode+'.csv')).open('x',newline='',encoding='ascii') as fp:
        w=csv.writer(fp)
        w.writerow(['frame0','cycles','upper_run','lower_run','left_knee_deg',
                    'right_knee_deg','left_lowest_cm','right_lowest_cm'])
        w.writerows(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Generate three synthetic BVH clips and CSVs.')
    parser.add_argument('--out',type=Path,default=Path('example'))
    folder=parser.parse_args().out
    folder.mkdir(parents=True,exist_ok=False)
    for mode in LENGTH:
        export(folder,mode)
    print('Created 3 BVH clips and 3 CSV files in',folder)
