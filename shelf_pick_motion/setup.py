from setuptools import find_packages, setup

package_name = 'shelf_pick_motion'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='deepika631585',
    maintainer_email='deepika631585@users.noreply.github.com',
    description='MoveIt helpers for the shelf cell: planning scene loader, motion client, reach test.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'scene_publisher = shelf_pick_motion.scene_publisher:main',
            'reach_test = shelf_pick_motion.reach_test:main',
            'gripper_init = shelf_pick_motion.gripper_init:main',
        ],
    },
)
