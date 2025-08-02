from setuptools import find_packages, setup

package_name = 'self_parker'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='moonlite',
    maintainer_email='moonlite@todo.todo',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            "auto_dock = self_parker.auto_docker:main",
            "start_motor = self_parker.motor_controller:main"
        ],
    },
)
