cmake_minimum_required(VERSION 2.8.12)

project(EasyDifferentiableRendering LANGUAGES C CXX CUDA)

set(CMAKE_CUDA_ARCHITECTURES "86")
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD 20)

if(WIN32)
	set(IMGUI_DEPS -limm32)
endif(WIN32)

SET(CMAKE_FIND_LIBRARY_SUFFIXES ".a")


find_package(glfw3 REQUIRED)

set(Utils_files

	# glad, to load opengl functions
	src/opengl_loader/glad.c

	# stb, to read and write png, jpeg, hdr files
	src/stb/stb_image.c

	# Imgui
	src/imgui/imgui_draw.cpp 
	src/imgui/imgui_widgets.cpp 
	src/imgui/imgui_tables.cpp	
	src/imgui/imgui.cpp 
	src/imgui/imgui_impl_glfw.cpp 
	src/imgui/imgui_impl_opengl3.cpp

	# Adds a progress bar widget to imgui
	src/imgui/progress_bar.cpp

	# An extension to Imgui for plots 
	src/implot/implot.cpp
	src/implot/implot_items.cpp

	# An extension to Imgui for file dialogs
	src/ImGuiFileDialog/ImGuiFileDialog.cpp

	src/tinyxml2/tinyxml2.cpp # read and write xml files

	src/GLText/gltext.c # A lib to write simple text with opengl

)

# Basic utilities for opengl objects, input management, image file loading
set(RenderingBase 
	src/RenderingBase/AsyncWorkers.cpp
	src/RenderingBase/Camera.cpp
	src/RenderingBase/CudaBuffer.cu
	src/RenderingBase/CudaGLInterop.cpp
	src/RenderingBase/CudaIntrospection.cu
	src/RenderingBase/CudaTimer.cu
	src/RenderingBase/GLBuffer.cpp
	src/RenderingBase/GLIntrospection.cpp
	src/RenderingBase/GLShaderLoader.cpp
	src/RenderingBase/Shader.cpp
	#src/RenderingBase/SharedContext.cpp
	src/RenderingBase/Texture2D.cpp
	src/RenderingBase/VAO.cpp
)

# Main program
add_executable(EasyDifferentiableRendering 
	src/EasyDifferentiableRendering.cu
	src/Window.cu
	src/Scene.cu
	src/SceneLoader.cpp
	src/CPUData.cpp
	src/VolumeRendering.cu
	src/SphericalHarmonics.cu
	src/PhotometricLoss.cu
	src/Smoothing.cu
	src/Adam.cu
	src/InitVolume.cu
	
	${RenderingBase} ${Utils_files}
)
target_link_libraries(EasyDifferentiableRendering PUBLIC glfw)
target_compile_options(EasyDifferentiableRendering PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
		--use_fast_math
		--ptxas-options=-v
#		-G
#		-g
		-Xcudafe="--diag_suppress=20012"
		>)

set_target_properties(EasyDifferentiableRendering PROPERTIES CUDA_SEPARABLE_COMPILATION ON)