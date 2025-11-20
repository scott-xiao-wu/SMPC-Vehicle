import matplotlib.pyplot as plt
import matplotlib as mpl

# Make a figure and axes with dimensions as desired.根据需要制作具有尺寸的图形和轴。
fig = plt.figure(figsize=(2, 4.5))
ax1 = fig.add_axes([0.05, 0.05, 0.2, 0.9])
#ax2 = fig.add_axes([0.05, 0.475, 0.9, 0.15])
#ax3 = fig.add_axes([0.05, 0.15, 0.9, 0.15])

# Set the colormap and norm to correspond to the data for which
# the colorbar will be used.设置颜色图和规范以对应于其数据
# # 将使用颜色条。
cmap = mpl.cm.viridis
norm = mpl.colors.Normalize(vmin=100, vmax=300)

# ColorbarBase derives from ScalarMappable and puts a colorbar
# in a specified axes, so it has everything needed for a
# standalone colorbar.  There are many more kwargs, but the
# following gives a basic continuous colorbar with ticks
# and labels.
cb1 = mpl.colorbar.ColorbarBase(ax1, cmap=cmap,
                                norm=norm,
                                orientation='vertical')
#cb1.set_label('Time step')
cb1.set_label('Iteration')
plt.show()
