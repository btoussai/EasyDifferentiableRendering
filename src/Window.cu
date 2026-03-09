#include "Window.cuh"

#include <iostream>
#include <string>

#include "RenderingBase/Camera.h"

#include "imgui/imgui.h"
#include "imgui/imgui_impl_glfw.h"
#include "imgui/imgui_impl_opengl3.h"
#include "ImGuiFileDialog/ImGuiFileDialog.h"
#include "IconFontCppHeaders/IconsFontAwesome5.h"

#include "GLText/gltext.h"

#include "Scene.cuh"
#include "SceneLoader.h"
#include "CPUData.h"

inline void HelpMarker(const char *desc, bool sameLine=true) {
	if(sameLine)ImGui::SameLine();
	ImGui::TextDisabled("(?)");
	if (ImGui::IsItemHovered()) {
		ImGui::BeginTooltip();
		ImGui::PushTextWrapPos(ImGui::GetFontSize() * 35.0f);
		ImGui::TextUnformatted(desc);
		ImGui::PopTextWrapPos();
		ImGui::EndTooltip();
	}
}

static void error_callback(int error, const char *description) {
	fprintf(stderr, "Error: %s\n", description);
	fflush(stderr);
}

static void myGlDebugCallback(GLenum source,
            GLenum type,
            GLuint id,
            GLenum severity,
            GLsizei length,
            const GLchar *message,
            const void *userParam){
	if(severity != GL_DEBUG_SEVERITY_NOTIFICATION){
		std::cout <<"" <<message <<std::endl;
	}
}

static void glad_callback_custom(const char *name, void *funcptr, int len_args,
		...) {
	GLenum error_code;

	(void) funcptr;
	(void) len_args;

	error_code = glad_glGetError();

	if (error_code != GL_NO_ERROR) {
		std::string type("UNKNOWN");
		if (error_code == GL_INVALID_ENUM) {
			type = "GL_INVALID_ENUM";
		} else if (error_code == GL_INVALID_OPERATION) {
			type = "GL_INVALID_OPERATION";
		} else if (error_code == GL_INVALID_VALUE) {
			type = "GL_INVALID_VALUE";
		} else if (error_code == GL_INVALID_INDEX) {
			type = "GL_INVALID_INDEX";
		} else if (error_code == GL_INVALID_FRAMEBUFFER_OPERATION) {
			type = "GL_INVALID_FRAMEBUFFER_OPERATION";
		} else if (error_code == GL_OUT_OF_MEMORY) {
			type = "GL_OUT_OF_MEMORY";
		} else if(error_code == GL_CONTEXT_LOST){
			type = "GL_CONTEXT_LOST";
		}

		std::cout << "ERROR " << error_code << " in " << name << " (" << type
				<< ")" << std::endl;

		if (error_code == GL_OUT_OF_MEMORY) {
			throw std::string("OpenGL Fatal Error: Out of memory");
		}
	}
}

static void framebuffer_size_callback(GLFWwindow *window, int width,
		int height) {
	glViewport(0, 0, width, height);
}

static double scroll;
static void scroll_callback(GLFWwindow *window, double xoffset,
		double yoffset) {
	scroll = yoffset;
}
static const ImWchar icons_ranges[] = { ICON_MIN_FA, ICON_MAX_FA, 0 };
static const std::vector<const char*> font_names = { "Default",
		"resources/Roboto-Medium.ttf", "resources/DroidSans.ttf",
		"resources/Cousine-Regular.ttf", "resources/Karla-Regular.ttf",
		"resources/ProggyClean.ttf" };

Window::Window(std::string title, int MULTISAMPLE_COUNT) :
w(NULL), MULTISAMPLE_COUNT(MULTISAMPLE_COUNT) {

	std::cout << "Initializing glfw..." << std::endl;
	/* Initialize the library */
	if (!glfwInit())
		throw "Error while initializing GLFW";

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
//	glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_FALSE);
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
	glfwWindowHint(GLFW_OPENGL_API, GLFW_TRUE);
	glfwWindowHint(GLFW_SAMPLES, MULTISAMPLE_COUNT);
	glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
	glfwWindowHint(GLFW_FOCUS_ON_SHOW, GLFW_TRUE);

	//Generate errors when the context is lost due to a TDR (Timeout Detection and Recovery)
	//This typically happens when a draw call takes too long to complete
	glfwWindowHint(GLFW_CONTEXT_ROBUSTNESS, GLFW_LOSE_CONTEXT_ON_RESET);

	/* Create a windowed mode window and its OpenGL context */
	w = glfwCreateWindow(800, 600, title.c_str(), NULL, NULL);
	if (!w) {
		glfwTerminate();
		throw std::string("Error while creating the window");
	}

	/* Make the window's context current */
	glfwMakeContextCurrent(w);

	/* Load the opengl functions pointers */
	gladLoadGLLoader((GLADloadproc) glfwGetProcAddress);

	std::cout << "Version: " << glGetString(GL_VERSION) << std::endl;
	std::cout << "Vendor: " << glGetString(GL_VENDOR) << std::endl;
	std::cout << "Renderer: " << glGetString(GL_RENDERER) << std::endl;
	std::cout << "GLSL Version: " << glGetString(GL_SHADING_LANGUAGE_VERSION) << std::endl;

	glfwSetErrorCallback(error_callback);
	glfwSetFramebufferSizeCallback(w, framebuffer_size_callback);
	glfwSetScrollCallback(w, scroll_callback);

	glEnable(GL_MULTISAMPLE);
	glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);

	glad_set_post_callback(glad_callback_custom);
	glDebugMessageCallback(myGlDebugCallback, nullptr);

	auto ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(ctx);
    ImGui_ImplOpenGL3_Init();
    ImGui_ImplGlfw_InitForOpenGL(w, true);

	reloadFonts();

	setTitle(title);
	if (fullscreen) {
		toogleFullscreen(fullscreen);
	}

	toogleVsync(vsync);

	ImGuiFileDialog::Instance()->SetExtentionInfos(".xml", ImVec4(0, 1, 0, 0.9f),
	ICON_FA_FILE);
	ImGuiFileDialog::Instance()->SetExtentionInfos(".png,.jpg",
			ImVec4(0, 1, 1, 0.9f), ICON_FA_FILE_IMAGE);

	// Initialize glText
	gltInit();

}

Window::~Window() {

	gltTerminate();
	ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
	glfwTerminate();
}

void Window::reloadFonts(){
	ImGuiIO &io = ImGui::GetIO();
	io.Fonts->Clear();

	if (fontIndex == 0) {
		fontSize = 13;
		io.Fonts->AddFontDefault();
	} else {
		io.Fonts->AddFontFromFileTTF(font_names[fontIndex], fontSize);
	}

	// merge in icons from Font Awesome
	ImFontConfig font_config;
	font_config.PixelSnapH = true;
	font_config.MergeMode = true;
	io.Fonts->AddFontFromFileTTF("resources/" FONT_ICON_FILE_NAME_FAS, fontSize,
			&font_config, icons_ranges);
	io.Fonts->Build();
	ImGui_ImplOpenGL3_DestroyDeviceObjects();
}
void Window::setTitle(std::string title){
	glfwSetWindowTitle(w, title.c_str());
}
void Window::toogleFullscreen(bool fullScreen){
	GLFWmonitor *monitor = glfwGetPrimaryMonitor();
	const GLFWvidmode *mode = glfwGetVideoMode(monitor);

	if (fullScreen) {
		glfwSetWindowMonitor(w, monitor, 0, 0, mode->width, mode->height,
				mode->refreshRate);
	} else {
		glfwSetWindowMonitor(w, nullptr, 0, 0, 800, 600, mode->refreshRate);
	}

	toogleVsync(vsync);
}
void Window::toogleVsync(bool vsync){
	glfwSwapInterval(vsync);
}


/**
 * returns the menu bar dimensions
 */
ImVec2 Window::ShowMainMenuBar(bool &quit, bool& shouldReloadFonts, Scene* scene) {

	ImVec2 menuBarSize = ImVec2(0, 0);

//	ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2, 8));
	ImGui::PushStyleVar(ImGuiStyleVar_ItemInnerSpacing, ImVec2(8, 8));

	if (ImGui::BeginMainMenuBar()) {
		menuBarSize = ImGui::GetWindowSize();

		if (ImGui::BeginMenu(ICON_FA_FILE " File")) {
			quit = ImGui::MenuItem("Quit", "");
			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Options")) {
			ImVec2 buttonSize =  ImVec2(ImGui::GetContentRegionAvailWidth(), ImGui::GetTextLineHeight()*1.5f);
			if (ImGui::Checkbox("Fullscreen", &fullscreen)) {
				toogleFullscreen(fullscreen);
			}
			ImGui::SameLine();
			if (ImGui::Checkbox("Vsync", &vsync)) {
				toogleVsync(vsync);
			}
			shouldReloadFonts |= ImGui::Combo("Font",
					&fontIndex, font_names.data(),
					font_names.size(), font_names.size());
			if (fontIndex != 0) {
				ImGui::SliderInt("Font size", &fontSize, 13,
						25);
				fontSize = std::min(std::max(fontSize, 13), 25);
				shouldReloadFonts |= ImGui::IsItemDeactivated();
			}
			ImGui::EndMenu();
		}
		if (ImGui::BeginMenu("Memory usage")) {

			if(scene){
				scene->memUsage(true);
			}

			ImGui::EndMenu();
		}else if(scene){
			scene->memUsage(false);
		}

//		SceneReferenceFrame::updateMainMenu();

		GLIntrospection::inspectObjects();

		ImGui::EndMainMenuBar();
	}

	ImGui::PopStyleVar();

	return menuBarSize;
}

static const std::vector<std::string> params_subset = {
		"Window#CalibrationFile",
		"Window#SequenceFile",
		"Window#BackgroundsDir",
		"Window#ExportDir",
		"SceneReferenceFrame#SceneScale",
		"SceneReferenceFrame#FrustumsLength",
		"SceneReferenceFrame#Rotation",
		"SceneReferenceFrame#Translation",
		"ReconstructionVolume#VolumeMinCorner",
		"ReconstructionVolume#VolumeExtent",
		"ReconstructionVolume#VoxelSize",
		"DifferentialRendering#activeCameras",
		"SceneReferenceFrame#ScaleMatrixRow0",
		"SceneReferenceFrame#ScaleMatrixRow1",
		"SceneReferenceFrame#ScaleMatrixRow2",
		"SceneReferenceFrame#ScaleMatrixRow3"
};

#include "RenderingBase/Camera.h"
#include "Scene.cuh"

void Window::mainloop() {
	GLShaderLoader shaderLoader("resources/shaders", "EasyDifferentiableRendering");

	bool shouldQuit = false;
	bool guisHovered = false;
	bool shouldReloadFonts = false;

	Camera camera;
	std::unique_ptr<Scene> scene;

	while (!glfwWindowShouldClose(this->w) && !shouldQuit) {
		if (shouldReloadFonts) {
			reloadFonts();
		}

		// Start the Dear ImGui frame
		ImGui_ImplOpenGL3_NewFrame();
		ImGui_ImplGlfw_NewFrame();
		ImGui::NewFrame();

		int width, height;
		glfwGetWindowSize(w, &width, &height);

		glfwGetFramebufferSize(w, &width, &height);

		ImVec2 menuBarSize = ShowMainMenuBar(shouldQuit, shouldReloadFonts, scene.get());
		// guis.StartWindow(true, menuBarSize, ImVec2(width, height));
		ImGui::Begin("Window");

		if(ImGui::Button("Reload Shaders")){
            shaderLoader.checkForFileUpdates();
        }

		camera.updateView(w, guisHovered, scroll);

		if (!scene) {
			// Find the calibration file

			ImGui::Separator();

			static bool clearShaderCache = false;

			if (ImGui::Button("Load scene")) {

				std::string root = "C:/Users/Briac/git/EasyDifferentiableRendering/decompressed_datasets/shinyhorse256_256/";
				std::string SceneConfigFile = root + "scene_config.txt";
				std::string SequenceFile = "sequence.xml";
				std::string CalibrationFile = "calib.xml";

				SceneInfo info = SceneLoader::load(
						SceneConfigFile,
						SequenceFile,
						CalibrationFile);

				if(clearShaderCache){
					shaderLoader.deleteCache();
				}

				const auto addCustomReplacements = [](std::unordered_map<std::string, std::string>& m){

				};
				// load glsl header files so they can be included by the shaders
				SceneLoader::loadHeaders(addCustomReplacements);
				scene = std::make_unique<Scene>(std::move(info));
			}

			ImGui::SameLine();
			ImGui::Checkbox("Clear Shader Cache", &clearShaderCache);

			glClearColor(0.5f, 0.5f, 0.5f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
		}else{
			scene->updateGUI(camera);

			glClearColor(0.25f, 0.25f, 0.25f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
			scene->render(camera);
		}


		ImGui::Separator();

		scroll = 0;

		GLenum status = glGetGraphicsResetStatus();
		if (status != GL_NO_ERROR) {
			throw std::string("OpenGL Fatal Error: A context reset has been detected, recovery is impossible.");
		}

		const bool windowHovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AnyWindow);

		glViewport(0, 0, width, height); // reset the viewport

		guisHovered = ImGui::GetIO().WantCaptureMouse;
		ImGui::End();
		ImGui::Render();
		ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

		glFinish();

		glfwSwapBuffers(this->w);
		glfwPollEvents();

		if(windowHovered){
			scroll = 0;
		}
	}

}
