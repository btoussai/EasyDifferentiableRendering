
bl_info = {
    "name" : "Create NeRF Dataset",
    "author" : "Briac Toussaint",
    "description" : "",
    "blender" : (2, 80, 0),
    "version" : (0, 0, 1),
    "location" : "",
    "warning" : "",
    "category" : "Generic"
}

import bpy
from mathutils import *
import time
import math
import random
import os
import numpy as np
import json
import threading
import sys
import xml.etree.cElementTree as ET
from xml.dom import minidom

out_data = None
background_pass = False

def writeCalib(path, transforms, dest, width, height):

    data = json.load(open(os.path.join(path,transforms)))
    nbCam = len(data["frames"])

    camera_angle_x = data["camera_angle_x"]

    K = np.eye(3)
    fx = width / (2.0 * math.tan(camera_angle_x / 2.0))
    fy = height / (2.0 * math.tan(camera_angle_x / 2.0))

    K[0, 0] = fx
    K[1, 1] = fy
    K[0, 2] = width / 2.0
    K[1, 2] = height / 2.0

    CalibrationResult = ET.Element("CalibrationResult")
    Information = ET.SubElement(CalibrationResult, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('units', "mm")
    Information.set('up', "+z")

    for i in range(0, nbCam):
        cameraNode = ET.SubElement(CalibrationResult, "Camera")
        cameraNode.set("id", str(i))
        cameraNode.set("width", str(width))
        cameraNode.set("height", str(height))

        frame = data["frames"][i]
        P = np.array(frame["transform_matrix"])
        P = np.linalg.inv(P)
        P = P[:3]

        row0 = np.copy(P[0])
        row1 = np.copy(P[1])
        row2 = np.copy(P[2])

        P[1] = -row1
        P[2] = -row2

        R = P[:, :3]
        T = P[:, 3]

        K_Node = ET.SubElement(cameraNode, "K")
        K_Node.text = ' '.join(str(k) for k in np.ravel(K))
        Distortion_Node = ET.SubElement(cameraNode, "Distortion")
        Distortion_Node.set("model", "opencv")
        Distortion_Node.set("K1", str(0.0))
        Distortion_Node.set("K2", str(0.0))
        Distortion_Node.set("P1", str(0.0))
        Distortion_Node.set("P2", str(0.0))
        Distortion_Node.set("K3", str(0.0))

        R_Node = ET.SubElement(cameraNode, "R")
        R_Node.text = ' '.join(str(r) for r in np.ravel(R))
        T_Node = ET.SubElement(cameraNode, "T")
        T_Node.text = ' '.join(str(t) for t in np.ravel(T))


    xmlstr = minidom.parseString(ET.tostring(CalibrationResult)).toprettyxml(indent="   ")
    f = open(path + "/" + dest, "w")
    f.write(xmlstr)
    f.close()


def writeSequence(path, exr=False):
    data = json.load(open(os.path.join(path,"transforms.json")))
    nbCam = len(data["frames"])

    Video = ET.Element("Video")
    Information = ET.SubElement(Video, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('fps', "30")
    Information.set('beginId', "0")
    Information.set('endId', "0")

    for i in range(0, nbCam):
        frame = data["frames"][i]
        cameraNode = ET.SubElement(Video, "Camera")
        cameraNode.set("id", str(i))
        cameraNode.set("path", "train")
        if exr:
            cameraNode.set("fileNameFormat", f"r_{i}.exr")
        else:
            cameraNode.set("fileNameFormat", f"r_{i}.png")

    xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
    f = open(path + ("/sequence_exr.xml" if exr else "/sequence.xml"), "w")
    f.write(xmlstr)
    f.close()

def combineBackgrounds(path, nbCam, exr=False):
    scene = bpy.data.scenes.new('scene_tmp')
    settings = scene.render.image_settings
    if exr:
        settings.color_depth = '16'
        settings.file_format = 'OPEN_EXR'
    else:
        settings.color_depth = '8'
        settings.file_format = 'PNG'


    for i in range(0, nbCam):
        if exr:
            bg_path = os.path.join(path, f"Backgrounds/cam-{i}.exr")
            fg_path = os.path.join(path, f"train/r_{i}.exr")
        else:
            bg_path = os.path.join(path, f"Backgrounds/cam-{i}.png")
            fg_path = os.path.join(path, f"train/r_{i}.png")

        image = bpy.data.images.load(fg_path)
        background = bpy.data.images.load(bg_path)
        np_image = np.asarray(image.pixels).reshape((image.size[0], image.size[1], 4))
        np_background = np.asarray(background.pixels).reshape((background.size[0], background.size[1], 4))
        
        print(fg_path, np_image.shape, " type: ", np_image.dtype)
        print(bg_path, np_background.shape, " type: ", np_background.dtype)

        alpha_mask = np_image[:, :, 3].reshape((image.size[0], image.size[1], 1))

        np_image = np_image * alpha_mask + np_background * (1.0 - alpha_mask)
        np_image[:, :, 3] = alpha_mask[:, :, 0]
        np_background[:, :, 3] = alpha_mask[:, :, 0]

        output_image = bpy.data.images.new("output_image", width=image.size[0], height=image.size[1], alpha=True, float_buffer=True)
        output_image.pixels = np_image.ravel()
        output_image.save_render(fg_path, scene=scene)
        output_image.pixels = np_background.ravel()
        output_image.save_render(bg_path, scene=scene)

def createSceneSettings(outDir, exr=False):
    dest_path = os.path.join(outDir, "scene_config_exr.txt" if exr else "scene_config.txt")
    print("Writing " + dest_path + "...")
    f = open(dest_path, "w")
    f.write(f"DifferentialRendering#activeCameras ivec4 -1 -1 -1 -1\n")
    f.write("ReconstructionVolume#VolumeExtent vec3 2.000000 2.000000 2.000000\n")
    f.write("ReconstructionVolume#VolumeMinCorner vec3 -1.000000 -1.00000 -1.000000\n")
    f.write("ReconstructionVolume#VoxelSize float 1.5\n")
    f.write("SceneReferenceFrame#Rotation vec3 90.000000 0.000000 0.000000\n")
    f.write("SceneReferenceFrame#Translation vec3 0.000000 0.000000 0.000000\n")
    f.write("SceneReferenceFrame#ScaleMatrixRow0 vec4 1.000000 0.000000 0.000000 0.000000\n")
    f.write("SceneReferenceFrame#ScaleMatrixRow1 vec4 0.000000 1.000000 0.000000 0.000000\n")
    f.write("SceneReferenceFrame#ScaleMatrixRow2 vec4 0.000000 0.000000 1.000000 0.000000\n")
    f.write("SceneReferenceFrame#ScaleMatrixRow3 vec4 0.000000 0.000000 0.000000 1.000000\n")
    f.write("SceneReferenceFrame#SceneScale float 1.500000\n")
    f.write(f"Window#BackgroundsDir string Backgrounds\n")
    f.write(f"Window#CalibrationFile string calib.xml\n")
    f.write(f"Window#EnvMapFile string none\n")
    f.write(f"Window#ExportDir string .\n")
    f.write(f"Window#SequenceFile string {'sequence_exr' if exr else 'sequence'}.xml\n")
    f.write(f"Window#imagePyramidLevels int 3\n")
    f.write(f"Window#segmentationPyramidLevel int 1\n")
    f.write(f"Window#RawImages bool 0\n")
    f.write(f"Window#EXRImages bool {'1' if exr else '0'}\n")
    f.close()

def listify_matrix(matrix):
    matrix_list = []
    for row in matrix:
        matrix_list.append(list(row))
    return matrix_list

def on_write(a, b):
    global background_pass
    use_pass_z = bpy.context.scene.view_layers[0].use_pass_z
    use_pass_normal = bpy.context.scene.view_layers[0].use_pass_normal

    tree = bpy.context.scene.node_tree
    currentFrame = bpy.data.scenes['Scene'].frame_current

    # Remove the frame number suffix on the image file names
    
    if bpy.context.scene.my_tool.exr_output:
        n0 = tree.nodes['Color Output']
        os.rename(n0.file_slots[0].path + f"{currentFrame:04d}.exr", n0.file_slots[0].path + f".exr")
    if use_pass_z and not background_pass:
        n1 = tree.nodes['Depth Output']
        os.rename(n1.file_slots[0].path + f"{currentFrame:04d}.exr", n1.file_slots[0].path + f".exr")
    if use_pass_normal and not background_pass:
        n2 = tree.nodes['Normal Output']
        os.rename(n2.file_slots[0].path + f"{currentFrame:04d}.exr", n2.file_slots[0].path + f".exr")

def render_shot(i, n, exr_output, use_pass_z, use_pass_normal):
    global out_data, background_pass
    
    mytool = bpy.context.scene.my_tool
    
    theta = math.pi * (math.sqrt(5.0) - 1.0) * i
    z = (i + 0.5) / n if mytool.hemisphere_distrib else (2.0 * (i + 0.5) / n - 1.0)
    print(z, i, n)
    phi = math.asin(z)

    distance = 4
    camera = bpy.data.objects["Camera"]
    camera.location[0] = distance * math.cos(phi) * math.cos(theta)
    camera.location[1] = distance * math.cos(phi) * math.sin(theta)
    camera.location[2] = distance * math.sin(phi)

    camera.rotation_euler[0] = 0
    camera.rotation_euler[1] = math.pi/2 - phi
    camera.rotation_euler[2] = theta
    
    scene = bpy.context.scene
    tree = bpy.context.scene.node_tree

    folder = "Backgrounds" if background_pass else "train"
    prefix = "cam-" if background_pass else "r_"
    scene.render.filepath = os.path.join(mytool.output_folder, f"{folder}/{prefix}{i}")
    if exr_output:
        n0 = tree.nodes['Color Output']
        n0.base_path = ""
        n0.file_slots[0].path  = scene.render.filepath
    if use_pass_z:
        n1 = tree.nodes['Depth Output']
        n1.base_path = ""
        n1.file_slots[0].path  = os.path.join(mytool.output_folder,f"{folder}/{prefix}{i}_depth")
    if use_pass_normal:
        n2 = tree.nodes['Normal Output']
        n2.base_path = ""
        n2.file_slots[0].path  = os.path.join(mytool.output_folder,f"{folder}/{prefix}{i}_normal")

    print("Rendering shot", i)
    bpy.ops.render.render(write_still=True)

    if not background_pass:
        frame_data = {
            'file_path': os.path.relpath(scene.render.filepath, mytool.output_folder),
            'transform_matrix': listify_matrix(bpy.data.objects["Camera"].matrix_world)
        }
        out_data['frames'].append(frame_data)

class MySettings(bpy.types.PropertyGroup):
    NUM_IMAGES : bpy.props.IntProperty(
        name = "Image Count",
        description = "Number of images to generate",
        default = 10,
        min = 1,
        max = 256
        )
    hemisphere_distrib : bpy.props.BoolProperty(
        name="Hemispherical distribution",
        description="True for a hemispherical distribution, False for a spherical distribution",
        default = True
        )
    output_folder : bpy.props.StringProperty(
        name="Output Folder",
        description="The output folder",
        default = "/tmp/"
        )
    exr_output : bpy.props.BoolProperty(
        name="EXR Output",
        description="Generate scene files with exr images",
        default = True
        )
    
class Start_Render(bpy.types.Operator):
    """ Renders all the images. The UI will be unresponsive during the duration of the rendering. """
    bl_idname = "render.multi"
    bl_label = "Start rendering"
    
    @classmethod
    def poll(cls, context):
        return True

    def execute(self, context):
        global out_data, background_pass
        scene = bpy.context.scene
        mytool = bpy.context.scene.my_tool

        # Data to store in JSON file
        out_data = {
            'camera_angle_x': bpy.data.objects['Camera'].data.angle_x
        }
        out_data['frames'] = []

        bpy.app.handlers.render_write.clear()
        bpy.app.handlers.render_write.append(on_write)
        exr_output=mytool.exr_output
        use_pass_z = scene.view_layers[0].use_pass_z
        use_pass_normal = scene.view_layers[0].use_pass_normal

        # hide all objects
        objects = []
        for obj in scene.objects: 
            if obj.type not in ('LIGHTS', 'CAMERA', 'VOLUME'):
                obj.hide_render = True
                objects.append(obj)

        self.setup_nodes(
            exr_output = exr_output,
            use_pass_z = False,
            use_pass_normal = False)

        # render backgrounds alone
        scene.render.film_transparent = False
        background_pass = True
        for i in range(mytool.NUM_IMAGES):
            print(f"Rendering background {i}")
            render_shot(i, mytool.NUM_IMAGES, exr_output, False, False)

        #unhide all objects
        for obj in objects:
            obj.hide_render = False

        self.setup_nodes(
            exr_output = exr_output,
            use_pass_z = use_pass_z,
            use_pass_normal = use_pass_normal)


        #render objects + backgrounds
        scene.render.film_transparent = True
        background_pass = False
        for i in range(mytool.NUM_IMAGES):
            print(f"Rendering image {i}")
            render_shot(i, mytool.NUM_IMAGES, exr_output, use_pass_z, use_pass_normal)
        
        with open(os.path.join(mytool.output_folder,'transforms.json'), 'w') as out_file:
            json.dump(out_data, out_file, indent=4)

        bpy.app.handlers.render_write.remove(on_write)
        print("Stopping rendering")
        currently_rendering = False
        stop_render = True
        stop_render = True

        writeCalib(mytool.output_folder, 
                       "transforms.json", "calib.xml",
                       scene.render.resolution_x,
                       scene.render.resolution_y
                       )
        
        writeSequence(mytool.output_folder, False)
        combineBackgrounds(mytool.output_folder, mytool.NUM_IMAGES, False)
        createSceneSettings(mytool.output_folder, False) 
    
        if exr_output:
            writeSequence(mytool.output_folder, True)
            combineBackgrounds(mytool.output_folder, mytool.NUM_IMAGES, True)
            createSceneSettings(mytool.output_folder, True) 
        
        return {"FINISHED"}
    
    def setup_nodes(self, exr_output, use_pass_z, use_pass_normal):
        scene = bpy.context.scene
        scene.use_nodes = True
        tree = scene.node_tree
        links = tree.links
        for n in tree.nodes:
            tree.nodes.remove(n)

        rl = tree.nodes.new('CompositorNodeRLayers')

        if exr_output:
            colorOutput = tree.nodes.new(type="CompositorNodeOutputFile")
            colorOutput.label = 'Color Output'
            colorOutput.name = 'Color Output'
            format = colorOutput.format
            format.file_format = "OPEN_EXR"
            format.color_depth = "16"
            format.color_mode = "RGBA"
            links.new(rl.outputs[0], colorOutput.inputs[0])
        if use_pass_z:
            depthOutput = tree.nodes.new(type="CompositorNodeOutputFile")
            depthOutput.label = 'Depth Output'
            depthOutput.name = 'Depth Output'
            format = depthOutput.format
            format.file_format = "OPEN_EXR"
            format.color_depth = "32"
            format.color_mode = "RGBA"
            links.new(rl.outputs['Depth'], depthOutput.inputs[0])
        if use_pass_normal:
            normalOutput = tree.nodes.new(type="CompositorNodeOutputFile")
            normalOutput.label = 'Normal Output'
            normalOutput.name = 'Normal Output'
            format = normalOutput.format
            format.file_format = "OPEN_EXR"
            format.color_depth = "16"
            format.color_mode = "RGBA"
            links.new(rl.outputs['Normal'], normalOutput.inputs[0])

class MyPanel(bpy.types.Panel):
    """Creates a Panel in the Object properties window"""
    bl_label = "Create NeRF Dataset"
    bl_idname = "OBJECT_PT_create_nerf_dataset"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "object"

    def draw(self, context):
        layout = self.layout

        camera = bpy.data.objects["Camera"]
        mytool = bpy.context.scene.my_tool

        # display the properties
        layout.prop(mytool, "output_folder")
        layout.prop(mytool, "hemisphere_distrib")
        layout.prop(mytool, "NUM_IMAGES")

        row = layout.row()
        row.prop(camera.data, "lens")

        row = layout.row()
        row.prop(bpy.context.scene.render, "resolution_x")
        row = layout.row()
        row.prop(bpy.context.scene.render, "resolution_y")
        row = layout.row()
        row.prop(bpy.context.scene.render, "resolution_percentage")

        row = layout.row()
        row.prop(bpy.context.scene.render, "engine")

        row = layout.row()
        row.prop(bpy.context.scene.view_layers[0], "use_pass_z")
        row.prop(bpy.context.scene.view_layers[0], "use_pass_normal")

        row = layout.row()
        row.prop(mytool, "exr_output")

        row = layout.row()
        row.operator("render.multi", text="Render Images")

def register():
    bpy.utils.register_class(MyPanel)
    bpy.utils.register_class(Start_Render)
    bpy.utils.register_class(MySettings)

    bpy.types.Scene.my_tool = bpy.props.PointerProperty(type=MySettings)

def unregister():
    bpy.utils.unregister_class(MyPanel)
    bpy.utils.unregister_class(Start_Render)
    bpy.utils.unregister_class(MySettings)

    del bpy.types.Scene.my_tool