from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rama_vision_follow'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml') + glob('config/*.json')),
        (os.path.join('share', package_name, 'scripts'), glob('scripts/*.sh')),
        (os.path.join('share', package_name, 'integration'), glob('integration/*.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Prima Aji Setyawan',
    maintainer_email='setyawan.ajiprima@gmail.com',
    description='RAMABOT V3 D435-Only Human Following with Crowd Tracking & Jetson Xavier NX Optimization',
    license='MIT',
    entry_points={
        'console_scripts': [
            'crowd_detector = rama_vision_follow.crowd_detector_node:main',
            'safe_follower = rama_vision_follow.safe_follower_node:main',
        ],
    },
)
