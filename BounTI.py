import os
import numpy as np
import slicer
from slicer.ScriptedLoadableModule import *
import logging
from scipy import ndimage as ndi
from skimage.morphology import ball
import gc
import vtk
import ctk
import qt
import vtk.util.numpy_support as numpy_support


class BounTI(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "BounTI"
        parent.categories = ["Segmentation"]
        parent.dependencies = []
        parent.contributors = [" Arthur Porto (UF)"]
        parent.helpText = """
        This module performs segmentation on a volume selected from the user scene.
        """
        parent.acknowledgementText = """
        This module was developed by Your Name at Your Institution.
        """

class BounTIWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)

        # Parameters Area
        parametersCollapsibleButton = ctk.ctkCollapsibleButton()
        parametersCollapsibleButton.text = "Parameters"
        self.layout.addWidget(parametersCollapsibleButton)

        parametersFormLayout = qt.QFormLayout(parametersCollapsibleButton)

        self.inputVolumeSelector = slicer.qMRMLNodeComboBox()
        self.inputVolumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.inputVolumeSelector.selectNodeUponCreation = True
        self.inputVolumeSelector.addEnabled = False
        self.inputVolumeSelector.removeEnabled = False
        self.inputVolumeSelector.noneEnabled = False
        self.inputVolumeSelector.showHidden = False
        self.inputVolumeSelector.showChildNodeTypes = False
        self.inputVolumeSelector.setMRMLScene(slicer.mrmlScene)
        parametersFormLayout.addRow("Input Volume: ", self.inputVolumeSelector)

        self.initialThresholdSlider = ctk.ctkSliderWidget()
        self.initialThresholdSlider.singleStep = 1
        self.initialThresholdSlider.minimum = 1
        self.initialThresholdSlider.maximum = 100
        self.initialThresholdSlider.value = 40
        parametersFormLayout.addRow("Initial Threshold: ", self.initialThresholdSlider)

        self.targetThresholdSlider = ctk.ctkSliderWidget()
        self.targetThresholdSlider.singleStep = 1
        self.targetThresholdSlider.minimum = 0
        self.targetThresholdSlider.maximum = 100
        self.targetThresholdSlider.value = 12
        parametersFormLayout.addRow("Target Threshold: ", self.targetThresholdSlider)

        self.segmentsSpinBox = qt.QSpinBox()
        self.segmentsSpinBox.setRange(1, 400)
        self.segmentsSpinBox.setValue(100)
        parametersFormLayout.addRow("Number of Segments: ", self.segmentsSpinBox)

        self.iterationsSpinBox = qt.QSpinBox()
        self.iterationsSpinBox.setRange(1, 100)
        self.iterationsSpinBox.setValue(30)
        parametersFormLayout.addRow("Iterations: ", self.iterationsSpinBox)

        self.applyButton = qt.QPushButton("Apply")
        self.applyButton.toolTip = "Run the segmentation."
        parametersFormLayout.addRow(self.applyButton)

        self.applyButton.clicked.connect(self.onApplyButton)
        self.inputVolumeSelector.currentNodeChanged.connect(self.onSelect)
        self.initialThresholdSlider.valueChanged.connect(self.onSelect)
        self.targetThresholdSlider.valueChanged.connect(self.onSelect)
        self.segmentsSpinBox.valueChanged.connect(self.onSelect)
        self.iterationsSpinBox.valueChanged.connect(self.onSelect)

        self.layout.addStretch(1)

        self.onSelect()

    def onSelect(self):
        self.applyButton.enabled = bool(self.inputVolumeSelector.currentNode())

    def onApplyButton(self):
        logic = BounTILogic()
        inputVolume = self.inputVolumeSelector.currentNode()
        initialThreshold = self.initialThresholdSlider.value*1000
        targetThreshold = self.targetThresholdSlider.value*1000
        segments = self.segmentsSpinBox.value
        iterations = self.iterationsSpinBox.value
        logic.run(inputVolume, initialThreshold, targetThreshold, segments, iterations)

class BounTILogic(ScriptedLoadableModuleLogic):
    def run(self, inputVolume, initialThreshold, targetThreshold, segments, iterations):
        if not inputVolume:
            logging.error("Input volume is invalid.")
            return False

        # Extract the volume array and ensure it is in 16-bit format
        volumeArray = slicer.util.arrayFromVolume(inputVolume)
        volumeArray = np.array(volumeArray, dtype=np.uint16)

        # Log the data type to ensure it is 16-bit
        logging.info(f"Volume data type after conversion: {volumeArray.dtype}")

        segmentedVolume, seed = self.segmentation(volumeArray, initialThreshold, targetThreshold, segments, iterations)

        if segmentedVolume is None:
            logging.error("Segmentation failed.")
            return False

        # Transpose the segmented volume to match VTK's (x, y, z) order
        segmentedVolume = np.transpose(segmentedVolume, (2, 1, 0))

        # Create a new labelmap volume node
        labelmapVolumeNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode")
        slicer.util.updateVolumeFromArray(labelmapVolumeNode, segmentedVolume)

        # Convert the labelmap volume node to a segmentation node
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(labelmapVolumeNode, segmentationNode)

        # Set the reference geometry from the input volume
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(inputVolume)

        return True


    def get_largest(self, label, segments):
        labels, _ = ndi.label(label)
        assert (labels.max() != 0)
        number = 0
        try:
            bincount = np.bincount(labels.flat)[1:]
            bincount_sorted = np.sort(bincount)[::-1]
            largest = labels - labels
            m = 0
            for i in range(segments):
                index = int(np.where(bincount == bincount_sorted[i])[0][m]) + 1
                ilargest = labels == index
                largest += np.where(ilargest, i + 1, 0)
                print(largest)
            if i == segments - 1:
                number = segments
        except:
            print(f"Number of segments should be reduced to {i}")
            if number == 0:
                number = i
        return largest, number

    def grow(self, labels, number):
        grownlabels = np.copy(labels)
        for i in range(number):
            filtered = np.where(labels == i + 1, 1, 0)
            grown = ndi.binary_dilation(np.copy(filtered), structure=ball(2)).astype(np.uint16)
            grownlabels = np.where(np.copy(grown), i + 1, np.copy(grownlabels))
            del grown
            del filtered
        return grownlabels

    def bbox2_3D(self, img):
        r = np.any(img, axis=(1, 2))
        c = np.any(img, axis=(0, 2))
        z = np.any(img, axis=(0, 1))

        rmin, rmax = np.where(r)[0][[0, -1]]
        cmin, cmax = np.where(c)[0][[0, -1]]
        zmin, zmax = np.where(z)[0][[0, -1]]

        return rmin, rmax, cmin, cmax, zmin, zmax

    def segmentation(self, volume_array, initial_threshold, target_threshold, segments, iterations, label=False, label_preserve=False, seed_dilation=False):
        try:
            print("Starting segmentation process")
            if not label:
                volume_label = volume_array > initial_threshold
            else:
                volume_label = label

            if not label_preserve:
                seed, number = self.get_largest(volume_label, segments)
                print(seed, number)
            else:
                seed = volume_label
                number = segments

            if seed_dilation:
                formed_seed = self.grow(seed, number)
            else:
                formed_seed = seed

            labeled_volume = np.copy(formed_seed)

            for i in range(iterations + 1):
                volume_label = volume_array > initial_threshold - (i * (initial_threshold - target_threshold) / iterations)
                volume_label = np.where(labeled_volume != 0, False, volume_label)
                for j in range(number):
                    rmin, rmax, cmin, cmax, zmin, zmax = self.bbox2_3D(labeled_volume == j + 1)
                    maximum = labeled_volume.shape
                    rmin, rmax = max(0, rmin - int((rmax - rmin) * 0.1)), min(int((rmax - rmin) * 0.1) + rmax, maximum[0])
                    cmin, cmax = max(0, cmin - int((cmax - cmin) * 0.1)), min(int((cmax - cmin) * 0.1) + cmax, maximum[1])
                    zmin, zmax = max(0, zmin - int((zmax - zmin) * 0.1)), min(int((zmax - zmin) * 0.1) + zmax, maximum[2])

                    temp_label = np.copy(volume_label)
                    reduced_labeled_volume = labeled_volume[rmin:rmax, cmin:cmax, zmin:zmax]
                    temp_label[rmin:rmax, cmin:cmax, zmin:zmax] = volume_label[rmin:rmax, cmin:cmax, zmin:zmax] + (reduced_labeled_volume == j + 1)

                    pos = np.where(reduced_labeled_volume == j + 1)
                    labeled_volume[rmin:rmax, cmin:cmax, zmin:zmax] = np.where(reduced_labeled_volume == j + 1, 0, reduced_labeled_volume)

                    labeled_temp, _ = ndi.label(temp_label[rmin:rmax, cmin:cmax, zmin:zmax])
                    index = labeled_temp[pos[0][0], pos[1][0], pos[2][0]] if pos[0].size > 0 else 1

                    relabelled = (labeled_temp == index)
                    labeled_volume[rmin:rmax, cmin:cmax, zmin:zmax] = np.where(relabelled, j + 1, labeled_volume[rmin:rmax, cmin:cmax, zmin:zmax])

                    # Free up memory
                    del temp_label, reduced_labeled_volume, labeled_temp, relabelled
                    gc.collect()
                        
            print("Segmentation process completed successfully")
            return labeled_volume, formed_seed
        except Exception as e:
            print(f"Segmentation error: {e}")
            return None, None



    
class BounTITest(ScriptedLoadableModuleTest):
    """
    This is the test case for your scripted module.
    Uses ScriptedLoadableModuleTest base class, available at:
    https://github.com/Slicer/Slicer/blob/master/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def setUp(self):
        """Do whatever is needed to reset the state - typically a scene clear will be enough."""
        slicer.mrmlScene.Clear(0)

    def runTest(self):
        """Run as few or as many tests as needed here."""
        self.setUp()
        self.test_ALPACA1()

    def test_ALPACA1(self):
        pass
