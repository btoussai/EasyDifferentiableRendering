
#ifndef SRC_WINDOW_H_
#define SRC_WINDOW_H_

#include "opengl_loader/glad/glad.h"
#include <GLFW/glfw3.h>

#include "./RenderingBase/GLShaderLoader.h"

#include <memory.h>
#include "imgui/imgui.h"

class Scene;

class Window {
public:
	Window(std::string title, int MULTISAMPLE_COUNT);
	virtual ~Window();
	void reloadFonts();
	void setTitle(std::string title);
	void toogleFullscreen(bool fullScreen);
	void toogleVsync(bool vsync);
	ImVec2 ShowMainMenuBar(bool &quit, bool& shouldReloadFonts, Scene* scene);
	void mainloop();
private:
	GLFWwindow* w;
	int MULTISAMPLE_COUNT;

	bool fullscreen = false;
	bool vsync = true;
	int fontIndex = 1;
	int fontSize = 16;

	int SH_ORDER = 0;
};

#endif /* SRC_WINDOW_H_ */
