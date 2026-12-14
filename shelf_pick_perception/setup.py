from setuptools import find_packages, setup

package_name = 'shelf_pick_perception'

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
    description='Camera-based item detection: dataset collection, training, evaluation, ROS service.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'collect_dataset = shelf_pick_perception.collect_dataset:main',
            'train_detector = shelf_pick_perception.train_detector:main',
            'evaluate_detector = shelf_pick_perception.evaluate_detector:main',
            'detector_node = shelf_pick_perception.detector_node:main',
        ],
    },
)
