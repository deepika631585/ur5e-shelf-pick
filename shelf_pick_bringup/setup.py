from glob import glob

from setuptools import setup

package_name = 'shelf_pick_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=[],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='deepika631585',
    maintainer_email='deepika631585@users.noreply.github.com',
    description='Launch files for the UR5e shelf pick-and-place simulation.',
    license='Apache-2.0',
)
