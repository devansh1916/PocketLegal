import React, { useState, useRef } from 'react';
import { View, StyleSheet, PanResponder, Dimensions } from 'react-native';
import Svg, { Path } from 'react-native-svg';
import { Logger } from '../services/Logger';

interface Point {
  x: number;
  y: number;
  t: number;
}

interface Stroke {
  points: Point[];
}

interface MathCanvasProps {
  onStrokeComplete: (strokes: Stroke[]) => void;
}

const MathCanvas: React.FC<MathCanvasProps> = ({ onStrokeComplete }) => {
  const [currentStroke, setCurrentStroke] = useState<Point[]>([]);
  const [allStrokes, setAllStrokes] = useState<Stroke[]>([]);
  
  const panResponder = useRef(
    PanResponder.create({
      onStartShouldSetPanResponder: () => true,
      onMoveShouldSetPanResponder: () => true,
      onPanResponderGrant: (evt) => {
        const { locationX, locationY } = evt.nativeEvent;
        const newPoint = { x: locationX, y: locationY, t: Date.now() };
        setCurrentStroke([newPoint]);
      },
      onPanResponderMove: (evt) => {
        const { locationX, locationY } = evt.nativeEvent;
        const newPoint = { x: locationX, y: locationY, t: Date.now() };
        setCurrentStroke((prev) => [...prev, newPoint]);
      },
      onPanResponderRelease: () => {
        if (currentStroke.length > 0) {
          const newStroke = { points: currentStroke };
          const updatedStrokes = [...allStrokes, newStroke];
          setAllStrokes(updatedStrokes);
          setCurrentStroke([]);
          onStrokeComplete(updatedStrokes);
          Logger.debug('Stroke Completed', { pointCount: currentStroke.length });
        }
      },
    })
  ).current;

  const renderPath = (stroke: Stroke, index: number) => {
    const d = stroke.points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x},${p.y}`)
      .join(' ');
    return <Path key={index} d={d} stroke="white" strokeWidth={3} fill="none" strokeLinecap="round" strokeLinejoin="round" />;
  };

  const currentPathD = currentStroke
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x},${p.y}`)
    .join(' ');

  return (
    <View style={styles.container} {...panResponder.panHandlers}>
      <Svg style={StyleSheet.absoluteFill}>
        {allStrokes.map(renderPath)}
        {currentStroke.length > 0 && (
          <Path d={currentPathD} stroke="#F7CE46" strokeWidth={4} fill="none" strokeLinecap="round" strokeLinejoin="round" />
        )}
      </Svg>
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#1C1C1E', // Match the card aesthetic
    borderRadius: 15,
    overflow: 'hidden',
  },
});

export default MathCanvas;
export type { Stroke, Point };
