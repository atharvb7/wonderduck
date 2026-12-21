"""Servo data for the 13-servo duck (datasheet values, derated for real use).

Hobby-servo datasheets quote stall torque; a servo can only hold about 60%
of that continuously without cooking, so the sim caps force at HOLD and
the torque check compares against it.
"""

SERVOS = {
    #            body L x W x H (mm)      tab span  hole pitch   g     stall Nm @6V  hold Nm  rad/s   price ₹
    "MG996R": dict(L=40.7, W=19.7, H=42.9, tab=54.5, holes=(49.5, 10.0), mass=55.0,
                   stall=1.08, hold=0.65, speed=7.5, shaft_off=10.0, tab_z=29.0, price=330),
    "MG90S":  dict(L=22.8, W=12.2, H=28.5, tab=32.5, holes=(27.8, 0.0), mass=13.4,
                   stall=0.21, hold=0.13, speed=10.5, shaft_off=6.0, tab_z=18.5, price=175),
    "SG90":   dict(L=22.2, W=11.8, H=31.0, tab=32.2, holes=(27.6, 0.0), mass=9.0,
                   stall=0.17, hold=0.10, speed=10.5, shaft_off=6.0, tab_z=18.5, price=0),  # owned
}
