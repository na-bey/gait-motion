"""歩き・小走りのコマと脚の角度を試す。Python 標準ライブラリだけで動く。

横から見て、進行方向を前、床からの高さを上とする。点は (前, 上)。
距離の単位は全てそろえる。角度の単位は度。人体の測定用ではない。
"""
from math import atan2, cos, degrees, hypot, isfinite, radians, sqrt
from typing import NamedTuple


class Angles(NamedTuple):
    knee: float       # 膝屈曲。伸び切ったら0
    shin: float       # すねの前傾。鉛直が0
    foot: float       # 足部のつま先下がり。水平が0
    ankle: float      # すねと足部の相対角。背屈を正とした目安


def _angle(horizontal, vertical):
    if not all(map(isfinite, (horizontal, vertical))) or not hypot(horizontal, vertical):
        raise ValueError("長さのある有限のベクトルを指定してください")
    return degrees(atan2(horizontal, vertical))


def _signed(angle):
    return (angle + 180) % 360 - 180


def angles(hip, knee, ankle, forward):
    """forward は足部の基準姿勢の前方軸を回転したベクトル。指先の位置とは別。"""
    thigh = _angle(hip[0] - knee[0], hip[1] - knee[1])
    shin = _angle(knee[0] - ankle[0], knee[1] - ankle[1])
    foot = _angle(-forward[1], forward[0])
    return Angles(_signed(shin - thigh), shin, foot, _signed(shin - foot))


def hip_height(hip_front, ankle, upper, lower, flex):
    """支持脚の目標屈曲角から股関節の高さを逆算。足首より高い側を採る。"""
    if not all(map(isfinite, (hip_front, *ankle, upper, lower, flex))):
        raise ValueError("有限の数値を指定してください")
    if min(upper, lower) <= 0 or not 0 <= flex < 180:
        raise ValueError("脚の長さと目標角度を確認してください")
    distance2 = upper**2 + lower**2 + 2*upper*lower*cos(radians(flex))
    rise2 = distance2 - (hip_front - ankle[0])**2
    if rise2 <= 0:
        raise ValueError("前後の間隔が広すぎます")
    return ankle[1] + sqrt(rise2)


def solve_knee(hip, ankle, upper, lower):
    """二円の交点のうち膝が前に出る側を選ぶ、真横からの簡易IK。"""
    if not all(map(isfinite, (*hip, *ankle, upper, lower))) or min(upper, lower) <= 0:
        raise ValueError("点の位置と長さを確認してください")
    dx, dz = ankle[0] - hip[0], ankle[1] - hip[1]
    d = hypot(dx, dz)
    if dz >= 0 or d < abs(upper-lower)-1e-9 or d > upper+lower+1e-9:
        raise ValueError("脚が届く範囲で股関節を足首より上に置いてください")
    along = (upper**2 - lower**2 + d**2) / (2*d)
    normal = sqrt(max(0, upper**2 - along**2))
    return (hip[0] + (along*dx - normal*dz)/d,
            hip[1] + (along*dz + normal*dx)/d)


class Timing(NamedTuple):
    cycles: float     # 左の接地を整数、右の接地を整数+0.5とした通算周期
    upper: float      # 上半身の小走りの割合
    lower: float      # 脚と骨盤の小走りの割合


def _ramp(value, begin, end):
    x = min(1., max(0., (value-begin)/(end-begin)))
    return x*x*(3-2*x)


def _progress(elapsed, start, end):
    # 1周期に要するコマ数を滑らかに変える。積分した時間から進み具合を復元。
    left, right = 0., 1.
    for _ in range(45):
        u = (left+right)*.5
        time = start*u + (end-start)*(u**3 - .5*u**4)
        if time < elapsed:
            left = u
        else:
            right = u
    return (left+right)*.5


def timing(frame):
    """30fps、396コマのループ用。歩く→小走り→歩く。0コマから数える。"""
    if not isfinite(frame):
        raise ValueError("有限のコマ番号を指定してください")
    t = frame % 396
    if t < 136:
        p = t/32
    elif t < 162:
        p = 4.25 + _progress(t-136, 32, 20)
    elif t < 282:
        p = 5.25 + (t-162)/20
    elif t < 308:
        p = 11.25 + _progress(t-282, 20, 32)
    else:
        p = 12.25 + (t-308)/32
    upper = _ramp(p, 4.29, 4.98) * (1-_ramp(p, 11.28, 11.992))
    lower = _ramp(p, 4.59, 4.848) * (1-_ramp(p, 11.59, 11.848))
    return Timing(p, upper, lower)


if __name__ == "__main__":
    # 例は架空の脚。①支持脚の高さ → ②膝の位置 → ③角度の読み戻し。
    ankle = (90, 100)
    hip = (0, hip_height(0, ankle, 400, 365, 16))
    knee = solve_knee(hip, ankle, 400, 365)
    print("股関節・膝・足首 (前, 上) mm")
    print(*(tuple(round(x, 1) for x in pt) for pt in (hip, knee, ankle)))
    print("膝屈曲、すねの前傾、足部の傾き、足首の目安 (度)")
    print(*(round(x, 1) for x in angles(hip, knee, ankle, (1, 0))))
    print("コマ,左足から数えた周期,上半身の小走り割合,下半身の小走り割合")
    for frame in (0, 136, 143, 150, 153, 162, 177, 282, 293, 308, 395):
        p, upper, lower = timing(frame)
        print(f"{frame},{p:.4f},{upper:.3f},{lower:.3f}")
