from setuptools import find_packages, setup

package_name = 'shelf_pick_orchestrator'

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
    description='Order manager: /order -> locate, pick, place, with /order_status feedback.',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'order_manager = shelf_pick_orchestrator.order_manager:main',
    ]},
)
